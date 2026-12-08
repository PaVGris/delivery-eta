import hashlib
import json
import time
from statistics import mean

from common import CFG, DAY, ROOT, quantile, save
from data import request
from service import Predictor


def canary(user):
    bucket = int.from_bytes(hashlib.sha256(user.encode()).digest()[:8],"big")
    return bucket < CFG["canary_share"]*2**64


def transition(log,stage,reason,day):
    stable = "artifacts/v1.json"
    state = dict(stage=stage,path=stable,candidate="artifacts/v2.json" if stage in ("shadow","canary") else None)
    save("artifacts/active.json",state)
    log.append(dict(day=day,reason=reason,**state))
    return state


def verdict(n,errors,p95):
    if n < CFG["min_canary"]:
        return "insufficient"
    if errors/n > CFG["error_limit"]:
        return "error_rate"
    if p95 > CFG["p95_budget_ms"]:
        return "latency"
    return "pass"


def replay(rows,train_rain):
    log, windows, records, cohorts = [],[],[],[]
    start = CFG["split_days"][-2]
    state = transition(log,"shadow","start",start)
    bad = 0
    clients = {f"artifacts/{v}.json":Predictor(ROOT/f"artifacts/{v}.json") for v in ("v1","v2")}
    for d in range(start,CFG["days"]):
        day = [r for r in rows if d*DAY <= r["decision"] < (d+1)*DAY]
        sample, actual = [],[]
        for i,r in enumerate(day):
            req = request(r)
            selected = state["stage"]=="canary" and canary(r["user_id"])
            shadow = state["stage"]=="shadow"
            path = state["candidate"] if selected else state["path"]
            if selected and d in (start+2,start+3):
                req = dict(req)
                req.pop("events")  # broken adapter for candidate traffic
            t = time.perf_counter_ns()
            code,out = clients[path](req)
            serialized = json.dumps(out)
            latency = (time.perf_counter_ns()-t)/1e6
            entry = dict(order_id=r["order_id"],user_id=r["user_id"],decision=r["decision"],
                         version=out["version"],status=code,ms=latency,reason=out.get("reason"),
                         hours=out.get("hours"),missing_events="events" not in req)
            if shadow:
                t = time.perf_counter_ns()
                sc,so = clients[state["candidate"]](req)
                json.dumps(so)
                sample.append((sc,(time.perf_counter_ns()-t)/1e6))
                entry.update(shadow_hours=so.get("hours"),shadow_version=so["version"])
            elif selected:
                sample.append((code,latency))
            records.append(entry)
            actual.append(entry)
        rain = mean(r["events"][0]["values"]["rain"] for r in day)
        p95 = quantile([ms for _,ms in sample],.95) if sample else None
        errors = sum(code!=200 for code,_ in sample)
        result = verdict(len(sample),errors,p95) if sample else "inactive"
        drift = abs(train_rain-rain)>.20
        windows.append(dict(day=d,stage=state["stage"],n=len(actual),candidate_n=len(sample),
                            candidate_errors=errors,candidate_p95_ms=p95,verdict=result,
                            missing=sum(e["missing_events"] for e in actual),
                            errors=sum(e["status"]!=200 for e in actual),
                            p95_ms=quantile([e["ms"] for e in actual],.95),rain_share=rain,
                            drift=drift,drift_action="inspect inputs and await mature MAE" if drift else None))
        bad = bad+1 if result in ("latency","error_rate") else 0
        if shadow and result=="pass":
            state = transition(log,"canary","shadow gate passed",d+1)
        elif bad>=2:
            state = transition(log,"stable","automatic rollback: "+result,d+1)
        for wait in (0,7*DAY+3600):
            asof=(d+1)*DAY+wait
            ready=sum(r["ready"]<=asof for r in day)
            e=[abs(r["hours"]-a["hours"]) for r,a in zip(day,actual) if r["ready"]<=asof and a["hours"] is not None]
            cohorts.append(dict(day=d,asof=asof,n=len(day),ready=ready,ready_fraction=ready/len(day),
                                successful_labeled=len(e),closed=bool(wait),mae=mean(e) if wait and e else None))
    save("reports/switches.json",log)
    save("reports/windows.json",windows)
    save("reports/cohorts.json",cohorts)
    save("reports/requests.json",records)
    return state

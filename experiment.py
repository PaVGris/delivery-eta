import hashlib
import json
import platform
import random
from collections import defaultdict
from statistics import mean

from benchmark import bench
from common import CFG, DAY, ROOT, digest, quantile, save
from data import generate, split
from model import calibrate, errors, ladder, metrics
from replay import replay


def paired_interval(baseline,model,rows):
    blocks = defaultdict(list)
    for r,a,b in zip(rows,errors(baseline,rows),errors(model,rows)):
        blocks[r["decision"]//DAY].append(abs(a)-abs(b))
    sums = [(sum(v),len(v)) for v in blocks.values()]
    rng = random.Random(CFG["seed"])
    samples=[]
    for _ in range(CFG["bootstrap_draws"]):
        draw=rng.choices(sums,k=len(sums))
        samples.append(sum(x for x,_ in draw)/sum(n for _,n in draw))
    return dict(block_days=len(sums),improvement= sum(x for x,_ in sums)/len(rows),
                ci95=[quantile(samples,.025),quantile(samples,.975)])


def main():
    rows=generate()
    bounds=CFG["split_days"]
    parts=[split(rows,a,b) for a,b in zip(bounds,bounds[1:])]
    # Reserve eight days before replay so the full test cohort is observable.
    parts[3]=split(rows,bounds[3],bounds[4]-8,asof=bounds[4])
    (train,val,cal,test,_)=[v for v,_ in parts]
    candidates=ladder(train,"v2")
    scores={b["kind"]:mean(map(abs,errors(b,val))) for b in candidates}
    selected=min(candidates,key=lambda b:scores[b["kind"]])
    best=calibrate(selected,cal)
    base=calibrate(candidates[0],cal)
    old=calibrate(ladder(train[:len(train)//2],"v1")[1],cal)
    for b in (old,best):
        save(f"artifacts/{b['version']}.json",b)
    subsets={"all":test,"far":[r for r in test if r["events"][0]["values"]["distance_km"]>=CFG["far_route_km"]],
             "rain":[r for r in test if r["events"][0]["values"]["rain"]]}
    report=dict(splits=[s for _,s in parts],validation=scores,winner=best["kind"],
                test={k:{"baseline":metrics(base,v),"winner":metrics(best,v)} for k,v in subsets.items()},
                paired=paired_interval(base,best,test))
    save("reports/quality.json",report)
    measurements={k:bench(ROOT/"artifacts/v2.json",test,cached) for k,cached in [("before",False),("after",True)]}
    save("reports/benchmark.json",measurements)
    state=replay(rows,mean(r["events"][0]["values"]["rain"] for r in train))
    # Perform one later update. Hold out two distinct, subsequent periods.
    learn,sl=split(rows,0,66)
    calibration,sc=split(rows,66,72)
    hold,sh=split(rows,72,82)
    candidate=calibrate(next(b for b in ladder(learn,"v3") if b["kind"]==best["kind"]),calibration)
    save("artifacts/v3.json",candidate)
    incumbent=json.loads((ROOT/state["path"]).read_text())
    current=metrics(incumbent,hold)
    new=metrics(candidate,hold)
    speed=bench(ROOT/"artifacts/v3.json",hold,True)
    gates=dict(mae=new["mae"]<=current["mae"]+.10, coverage=.87<=new["coverage"]<=.93,
               width=new["width"]<=12, latency=speed["p95_ms"]<=CFG["p95_budget_ms"],errors=speed["errors"]==0)
    # A passing offline update enters shadow for the next release.
    if all(gates.values()):
        state.update(stage="shadow",candidate="artifacts/v3.json")
        save("artifacts/active.json",state)
    save("reports/update.json",dict(splits=[sl,sc,sh],incumbent=current,candidate=new,gates=gates,
                                    result=state,benchmark=speed))
    sources=sorted([*ROOT.glob("*.py"),*ROOT.glob("tests/*.py"),ROOT/"config.json",ROOT/"requirements.txt"])
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    code_id=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    save("artifacts/manifest.json",dict(code_sha256=code_id,sources=hashes,python=platform.python_version(),
         seed=CFG["seed"],data_sha256=digest(ROOT/"data/orders.jsonl"),
         bundles={p.name:digest(p) for p in sorted((ROOT/"artifacts").glob("v*.json"))}))
    table=["| Срез | Заказы | MAE медианы, ч | MAE модели, ч | Покрытие | Ширина, ч |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,item in report["test"].items():
        a,b=item["baseline"],item["winner"]
        table.append(f"| {k} | {b['n']} | {a['mae']:.3f} | {b['mae']:.3f} | {b['coverage']:.2%} | {b['width']:.2f} |")
    table+=["","| Вариант | Размер, Б | Пик Python, Б | HTTP p50, мс | HTTP p95, мс | Ядро p50, мкс | MAE, ч |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k,b in measurements.items():
        table.append(f"| {k} | {b['artifact_bytes']} | {b['python_peak_bytes']} | {b['p50_ms']:.2f} | {b['p95_ms']:.2f} | {b['model_p50_us']:.2f} | {b['mae']:.3f} |")
    (ROOT/"reports/results.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    print("Selected",best["kind"],"MAE",report["test"]["all"]["winner"]["mae"],"update",gates)


if __name__=="__main__":
    main()

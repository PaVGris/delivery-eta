import json
import random

from common import CFG, DAY, FEATURES, ROOT


def generate():
    rng = random.Random(CFG["seed"])
    rows = []
    for day in range(CFG["days"]):
        for slot in range(CFG["orders_per_day"]):
            i = len(rows)
            t = day * DAY + slot * DAY // CFG["orders_per_day"]
            rain_p = CFG["replay_rain_probability"] if day >= CFG["split_days"][-2]+4 else CFG["rain_probability"]
            x = [rng.uniform(*CFG["distance_uniform_km"]), rng.uniform(*CFG["load_uniform"]), int(rng.random() < rain_p)]
            hours = min(168, max(1, 12 + .04*x[0] + 18*x[1] + 6*x[2] + rng.gauss(0, 3)))
            end = t + hours * 3600
            rows.append(dict(order_id=f"o{i}", user_id=f"u{rng.randrange(600)}", decision=t,
                             events=[dict(event=t-120, arrived=t-60, values=dict(zip(FEATURES,x))),
                                     dict(event=t-30, arrived=t+60, values=dict(zip(FEATURES,[x[0],rng.random(),x[2]])))],
                             hours=hours, completed=end, ready=end+rng.uniform(0,3600)))
    path = ROOT / "data/orders.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for r in rows:
            out.write(json.dumps(r,separators=(",",":"))+"\n")
    return rows


def snapshot(events, t):
    valid = [e for e in events if e["event"] <= t and e["arrived"] <= t]
    if not valid:
        raise TimeoutError("features_unavailable")
    return max(valid, key=lambda e:(e["event"],e["arrived"]))["values"]


def split(rows, start, end, asof=None):
    cutoff = (end if asof is None else asof) * DAY
    period = [r for r in rows if start*DAY <= r["decision"] < end*DAY]
    mature = [r for r in period if r["ready"] <= cutoff]
    return mature, dict(start_day=start, end_day=end, asof_seconds=cutoff, total=len(period), mature=len(mature),
                        excluded=len(period)-len(mature))


def request(r):
    return {k:r[k] for k in ("order_id","user_id","decision","events")}

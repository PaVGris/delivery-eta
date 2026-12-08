import http.client
import json
import platform
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from statistics import median, mean

from common import CFG, quantile
from data import request,snapshot
from model import predict
from service import Predictor,server


def bench(path,rows,cached):
    requests = [request(r) for r in rows[:30]]
    payloads = [json.dumps(r).encode() for r in requests]
    srv = server(path,0,cached)
    thread = threading.Thread(target=srv.serve_forever,daemon=True)
    thread.start()
    def call(i,due):
        conn = http.client.HTTPConnection("127.0.0.1",srv.server_port,timeout=4)
        try:
            conn.request("POST","/predict",body=payloads[i])
            response = conn.getresponse()
            body = json.loads(response.read())
            return dict(i=i,status=response.status,ms=(time.perf_counter()-due)*1000,hours=body.get("hours"))
        except OSError:
            return dict(i=i,status=503,ms=(time.perf_counter()-due)*1000,hours=None)
        finally:
            conn.close()
    raw = []
    try:
        for i in range(10):
            call(i,time.perf_counter())
        with ThreadPoolExecutor(4) as pool:
            for repeat in range(3):
                start = time.perf_counter()
                jobs = []
                for i in range(len(requests)):
                    due = start+i/CFG["rps"]
                    time.sleep(max(0,due-time.perf_counter()))
                    jobs.append(pool.submit(call,i,due))
                raw.extend(dict(f.result(),repeat=repeat) for f in jobs)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join()
    tracemalloc.start()
    client = Predictor(path,cached)
    for r in requests:
        client(r)
    _,peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Isolate parsing + model evaluation from the HTTP timer.
    core = []
    values = snapshot(requests[0]["events"],requests[0]["decision"])
    for _ in range(300):
        start = time.perf_counter_ns()
        predict(client.bundle or json.loads(client.payload),values)
        core.append((time.perf_counter_ns()-start)/1000)
    latency = [v["ms"] for v in raw]
    valid = [v for v in raw if v["status"]==200]
    return dict(p50_ms=median(latency),p95_ms=quantile(latency,.95),errors=len(raw)-len(valid),
                mae=mean(abs(rows[v["i"]]["hours"]-v["hours"]) for v in valid) if valid else None,
                model_p50_us=median(core),model_p95_us=quantile(core,.95),artifact_bytes=path.stat().st_size,
                python_peak_bytes=peak,rps_offered=CFG["rps"],machine=platform.platform(),
                cpu=platform.processor(),raw=raw,core_raw_us=core)

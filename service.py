import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import FEATURES, ROOT
from data import snapshot
from model import predict


class Predictor:
    def __init__(self, path, cached=True, lookup=snapshot):
        self.payload = path.read_bytes()
        self.bundle = json.loads(self.payload) if cached else None
        self.lookup = lookup

    def __call__(self, req):
        b = self.bundle or json.loads(self.payload)
        try:
            if not isinstance(req,dict) or any(not isinstance(req[k],str) or not req[k] for k in ("order_id","user_id")):
                raise ValueError
            t = req["decision"]
            events = req["events"]
            if type(t) not in (int,float) or not math.isfinite(t) or not isinstance(events,list):
                raise ValueError
            for event in events:
                if any(type(event[k]) not in (int,float) or not math.isfinite(event[k]) for k in ("event","arrived")):
                    raise ValueError
            x = self.lookup(events,t)
            for k,upper in zip(FEATURES,[1000,1,1]):
                if type(x[k]) not in (float,int) or not 0 <= x[k] <= upper:
                    raise ValueError
            if x["rain"] not in (0,1):
                raise ValueError
            hours = predict(b,x)
        except TimeoutError:
            return 200,dict(order_id=req["order_id"],version=b["version"],hours=b["fallback"],
                            source="train_median",reason="features_unavailable",interval90=None)
        except (ValueError,TypeError,KeyError):
            return 422,dict(version=b["version"],reason="invalid_contract")
        return 200,dict(order_id=req["order_id"],version=b["version"],hours=hours,source=b["kind"],
                        reason=None,interval90=[hours-b["radius"],hours+b["radius"]])


def server(path, port, cached=True, candidate_path=None, stage="stable"):
    stable = Predictor(path,cached)
    candidate = Predictor(candidate_path,cached) if candidate_path else None
    def predictor(req):
        if candidate and isinstance(req,dict) and isinstance(req.get("user_id"),str):
            if stage == "shadow":
                candidate(req)
            elif stage == "canary":
                from replay import canary
                if canary(req["user_id"]):
                    return candidate(req)
        return stable(req)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length",0))
                if not 0 < length <= 65536:
                    raise ValueError
                status, result = predictor(json.loads(self.rfile.read(length)))
            except (ValueError,UnicodeError):
                status,result = 400,{"reason":"invalid_json"}
            body = json.dumps(result,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self,*args):
            pass
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8000)
    args = p.parse_args()
    state = json.loads((ROOT/"artifacts/active.json").read_text())
    candidate = ROOT/state["candidate"] if state.get("candidate") else None
    server(ROOT/state["path"],args.port,candidate_path=candidate,stage=state["stage"]).serve_forever()

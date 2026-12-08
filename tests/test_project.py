import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common import CFG, DAY, FEATURES
from data import generate, request, snapshot, split
from model import calibrate, ladder, predict
import replay
from service import Predictor


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        with patch("data.ROOT",cls.root):
            cls.rows=generate()
        models=ladder(cls.rows[:120],"v1")
        cls.bundle=calibrate(models[1],cls.rows[120:240])
        (cls.root/"artifacts").mkdir()
        for v in ("v1","v2"):
            (cls.root/f"artifacts/{v}.json").write_text(json.dumps(dict(cls.bundle,version=v)))
        cls.client=Predictor(cls.root/"artifacts/v1.json")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_pit(self):
        r=self.rows[0]
        self.assertEqual(self.client(request(r)),self.client(dict(request(r),events=r["events"][:1])))
        event=r["events"][0]
        for key in ("event","arrived"):
            with self.assertRaises(TimeoutError):
                snapshot([dict(event,**{key:1})],0)
        self.assertEqual(snapshot([dict(event,event=0,arrived=0)],0),event["values"])

    def test_parity_and_input_order(self):
        r=self.rows[0]
        vals=r["events"][0]["values"]
        payload=dict(request(r),events=[dict(r["events"][0],values=dict(reversed(list(vals.items()))))])
        self.assertEqual(self.client(payload)[1]["hours"],predict(self.bundle,vals))

    def test_required_and_unknown_weather(self):
        r=request(self.rows[0])
        del r["order_id"]
        self.assertEqual(self.client(r)[0],422)
        r=request(self.rows[0])
        event=r["events"][0]
        r["events"]=[dict(event,values=dict(event["values"],rain="snow"))]
        self.assertEqual(self.client(r)[0],422)

    def test_dependency_timeout(self):
        def timeout(events,t):
            raise TimeoutError
        client=Predictor(self.root/"artifacts/v1.json",lookup=timeout)
        status,result=client(request(self.rows[0]))
        self.assertEqual((status,result["reason"],result["hours"]),(200,"features_unavailable",self.bundle["fallback"]))

    def test_maturity(self):
        rows=[dict(decision=0,ready=DAY),dict(decision=1,ready=DAY+1),dict(decision=DAY,ready=DAY)]
        self.assertEqual(split(rows,0,1)[0],rows[:1])

    def test_release(self):
        out={}
        with patch("replay.ROOT",self.root),patch("replay.save",side_effect=lambda p,v:out.update({p:v})):
            state=replay.replay(self.rows,.25)
        self.assertEqual(state["path"],"artifacts/v1.json")
        self.assertIsNone(state["candidate"])
        self.assertEqual([x["stage"] for x in out["reports/switches.json"]],["shadow","canary","stable"])
        restored=Predictor(self.root/state["path"])
        self.assertEqual(restored.bundle,self.bundle)
        self.assertEqual(restored(request(self.rows[0])),self.client(request(self.rows[0])))
        self.assertEqual(replay.verdict(2,2,200),"insufficient")
        self.assertEqual(replay.verdict(100,0,101),"latency")
        self.assertTrue(all(c["mae"] is None for c in out["reports/cohorts.json"] if not c["closed"]))

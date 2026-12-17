from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from policy import decide
from reconcile import reconcile

ROOT = Path(__file__).resolve().parents[1] / "lab"
Q = dict(readable=True,width=640,height=480,mean=100,std=50,saturated_fraction=0.)
P = dict(class_id=0,score=.9,xyxy=[100,80,540,400])
C = dict(class_id=1,score=.9,xyxy=[200,120,300,200])
D = dict(class_id=2,score=.99,xyxy=[220,240,250,270])


class LabTest(unittest.TestCase):
    def test_readable(self):
        for q in (None,dict(Q,readable="false"),dict(Q,readable=1)):
            self.assertEqual(decide([P,C],q)["status"],"ERROR")

    def test_broken_box(self):
        for box in ({1:0,2:0,3:0,4:0},[0,0,320,10**400]):
            self.assertEqual(decide([P,dict(C,xyxy=box)],Q)["status"],"ERROR")

    def test_huge(self):
        r=decide([P,dict(C,xyxy=[0,0,640,480])],Q)
        self.assertEqual(r,dict(status="REVIEW",reason="CONNECTOR_EXTENT"))

    def test_edge(self):
        for x,expected in [(100,"OK"),(99,"REVIEW")]:
            r=decide([P,dict(C,xyxy=[x,120,300,200])],Q)
            self.assertEqual(r["status"],expected)

    def test_precedence(self):
        self.assertEqual(decide([P,D],Q)["reason"],"CONNECTOR_UNCERTAIN")
        self.assertEqual(decide([P,C,D],Q)["status"],"NG")

    def test_missing(self):
        r=reconcile(ROOT/"plan.csv",ROOT/"received.csv")
        self.assertEqual(r["missing_ids"],["P02"])
        self.assertEqual(r["reported_errors"],["P06"])
        self.assertEqual(r["ng_to_ok_rate"],1/3)
        self.assertEqual(r["error_rate_all"],2/6)

    def test_reject(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"trial.csv"
            for a in ("P01,OK\nP01,OK","P02 ,OK","P07,OK","P01,","P01,AB","P01,OK,NG"):
                f.write_text("product_id,status\n"+a,encoding="utf8")
                with self.assertRaises(ValueError):
                    reconcile(ROOT/"plan.csv",f)

    def test_all_missing(self):
        with TemporaryDirectory() as d:
            f=Path(d)/"trial.csv"
            f.write_text("product_id,status\n",encoding="utf8")
            self.assertEqual(reconcile(ROOT/"plan.csv",f)["error_rate_all"],1)

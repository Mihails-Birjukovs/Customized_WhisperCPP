import tempfile,unittest,wave,time
from pathlib import Path
from adaptive_whisper.boundary_search import BoundarySearchPolicy,propose_boundary_alternatives
from adaptive_whisper.diagnostics import parse_srt
from adaptive_whisper.stitch import fmt

def srt(rows):
    return "".join(f"{i}\n{fmt(a)} --> {fmt(b)}\n{t}\n\n" for i,(a,b,t) in enumerate(rows,1))

class BoundarySearchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.audio=Path(self.tmp.name)/"fixture.wav"
        with wave.open(str(self.audio),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            w.writeframes((1000).to_bytes(2,"little",signed=True)*16000*12)
        self.base=srt([(0,3000,"Earlier words"),(3900,4300,"Near the edge"),(8500,11500,"Later words")])
        self.retry=srt([(4500,7900,"Recovered center")])
    def run_search(self,base=None,retry=None,scope=(4000,8000),**kwargs):
        return propose_boundary_alternatives(self.base if base is None else base,self.retry if retry is None else retry,
               audio=self.audio,duration_ms=12000,decoded_scope_ms=scope,**kwargs)
    def test_candidate_retains_original_whole_cues(self):
        orig,alts,r=self.run_search()
        self.assertNotIn("Near the edge",orig)
        self.assertGreater(len(alts),0)
        self.assertFalse(r["automatic_promotion"])
        original_inputs={(c.start_ms,c.end_ms,c.text) for c in parse_srt(self.base+self.retry)}
        for text,rep in alts.values():
            self.assertTrue(all((c.start_ms,c.end_ms,c.text) in original_inputs for c in parse_srt(text)))
            self.assertIn("Near the edge",text)
            self.assertLess(rep["hazards_count"],sum(r["original_hazards"].values()))
        for row in r["candidates"]:
            a,b=row["ownership_ms"];self.assertTrue(4000<=a<b<=8000)
    def test_reject_nonlocal_change(self):
        base=srt([(0,1000,"Earlier"),(1000,7200,"Long disputed cue"),(8500,11500,"Later")])
        _,alts,r=self.run_search(base=base)
        self.assertTrue(any("CHANGE_OUTSIDE_FIXED_GUARD" in x["reasons"] for x in r["candidates"]))
        self.assertTrue(all("Long disputed cue" not in text for text,_ in alts.values()))
    def test_full_scope_no_interior(self):
        _,alts,r=self.run_search(scope=(0,12000))
        self.assertEqual(alts,{})
        self.assertEqual(r["status"],"NO_INTERIOR_HAZARDOUS_BOUNDARY")
    def test_deadline(self):
        with self.assertRaises(TimeoutError):self.run_search(deadline=time.perf_counter()-1)
    def test_invalid_budget(self):
        with self.assertRaises(ValueError):BoundarySearchPolicy(max_variants=2)

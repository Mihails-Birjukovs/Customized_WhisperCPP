"""Offline checks for bounded alternatives and exact energy-mask reuse."""
import tempfile,time,unittest,wave,json,hashlib
from pathlib import Path
from dataclasses import asdict,replace
import test_controller as tc
from adaptive_whisper.backend import DecodeProfile,WhisperCppAdapter,Engine,sha256_file
from adaptive_whisper.coverage import CoveragePolicy,energy_mask,energy_masks_many,region_energy_from_mask,region_energy_coverage
from adaptive_whisper.candidate_review import CandidateReviewPolicy,energy_review
from adaptive_whisper.controller import AdaptivePolicy,RetryStrategy,run_adaptive

class ReceiptFake(tc.FakeAdapter):
    def input_hashes(self,audio,model_name,vad_name):
        return {"audio":sha256_file(audio),"binary":"fixture-binary","model":"fixture-model","vad":"fixture-vad"}
    def run_once(self,audio,model_name,vad_name,output_dir,profile,timeout_s=600,expected_hashes=None):
        hashes=self.input_hashes(audio,model_name,vad_name)
        if expected_hashes is not None and hashes!=expected_hashes:raise ValueError("Mismatch")
        r=super().run_once(audio,model_name,vad_name,output_dir,profile,timeout_s)
        (output_dir/"stderr.log").write_text("auto-detected language: lt (p = 0.21)" if profile.language=="auto" else "explicit lv",encoding="utf-8")
        r.update(hashes=hashes,profile=asdict(profile),timed_out=False)
        (output_dir/"result.json").write_text(json.dumps(r),encoding="utf-8")
        return r

class Stage24Tests(unittest.TestCase):
    def make_wav(self,p,seconds=10):
        with wave.open(str(p),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            # alternating quiet, short loud, bridged gap and sustained energy
            for i in range(seconds*10):
                v=[0,5,1000,0,1000,1000,1000,60,0,0][i%10]
                w.writeframes(v.to_bytes(2,"little",signed=True)*1600)
    def test_energy_masks_and_roi_exact(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"audio.wav";self.make_wav(p)
            ps=tuple(CoveragePolicy(energy_dbfs=x) for x in (-48.,-42.,-36.))
            masks,n=energy_masks_many(p,ps)
            srt=tc.synthetic_cues([(50,4300,"fixture"),(5000,6900,"fixture second")])
            for mask,policy in zip(masks,ps):
                self.assertEqual((mask,n),energy_mask(p,policy))
                for a,b in [(0,n),(123,6700),(5500,8900)]:
                    self.assertEqual(region_energy_from_mask(mask,n,srt,a,b,policy),region_energy_coverage(p,srt,a,b,policy))
            with self.assertRaises(TimeoutError):energy_masks_many(p,ps,deadline=time.perf_counter()-1)
    def test_long_source_supported(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"audio.wav";self.make_wav(p,241)
            base=tc.synthetic_cues([(0,241000,"fixture")])
            r=energy_review(p,base,base,241000,((200000,220000),),CandidateReviewPolicy())
            self.assertEqual(r["status"],"EXPLORATORY_MEASURED")
            self.assertEqual(r["flags"],[])
    def invoke(self,p,jobs,enabled=True,ms=20000):
        audio=p/"audio.wav";hist=p/"baseline.srt";self.make_wav(audio)
        phrase="The decoder repeats this distinctive phrase."
        hist.write_text(tc.synthetic_cues([(0,2000,phrase),(2000,4000,phrase),(4000,6000,phrase)]),encoding="utf-8")
        fake=ReceiptFake()
        policy=AdaptivePolicy(strategies=(RetryStrategy("review",8000,0,0,0,1),),
            max_attempts=1,max_total_jobs=jobs,max_total_decode_ms=ms,
            candidate_review=CandidateReviewPolicy(expected_language="lv",energy_review=False,execute_language_retries=enabled))
        result=run_adaptive(p,fake,audio,hist,False,p/"new","m.bin","v.bin",DecodeProfile(),policy)
        return result,fake
    def test_alternate_executes_only_with_shared_budget(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r,f=self.invoke(p,2)
            a=r["candidate_review"]["alternate_language_candidates"]
            self.assertEqual(a["charged_jobs"],1)
            self.assertEqual(a["rows"][0]["status"],"SEPARATE_REVIEW_CANDIDATE")
            self.assertEqual(r["native_jobs_executed"],2)
            self.assertEqual(r["total_transcribed_audio_ms"],12000)
            self.assertEqual([x["profile"].language for x in f.calls],["auto","lv"])
            self.assertEqual(r["selected_provisional_attempt"],1)
            self.assertFalse(a["automatic_promotion"])
    def test_no_budget_and_disabled(self):
        for jobs,enabled,ms,expected in [(1,True,20000,"DEFERRED_SHARED_BUDGET"),(2,True,10000,"DEFERRED_SHARED_BUDGET"),(2,False,20000,"DISABLED")]:
            with tempfile.TemporaryDirectory() as d:
                r,f=self.invoke(Path(d),jobs,enabled,ms)
                a=r["candidate_review"]["alternate_language_candidates"]
                self.assertEqual(a["rows"][0]["status"] if enabled else a["status"],expected)
                self.assertEqual(len(f.calls),1)
    def test_requires_explicit_language(self):
        with self.assertRaises(ValueError):CandidateReviewPolicy(execute_language_retries=True)

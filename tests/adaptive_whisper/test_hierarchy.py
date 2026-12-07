"""Synthetic hierarchy qualification: no model or private recording."""
import tempfile,unittest,wave,json
from pathlib import Path
from dataclasses import asdict,replace
from adaptive_whisper.backend import DecodeProfile,sha256_file
from adaptive_whisper.recovery import RetryWindow
from adaptive_whisper.hierarchy import HierarchyPolicy,ReusedParent,run_hierarchy
from adaptive_whisper.stitch import fmt

def srt(rows):
    return "".join(f"{i}\n{fmt(a)} --> {fmt(b)}\n{t}\n\n" for i,(a,b,t) in enumerate(rows,1))

class Adapter:
    def __init__(self,fail_child=False):
        self.calls=[];self.fail_child=fail_child
    def input_hashes(self,audio,model_name,vad_name):
        return dict(model="fixture-model",vad="fixture-vad",binary="fixture-binary",audio=sha256_file(audio))
    def run_once(self,audio,model_name,vad_name,output_dir,profile,timeout_s,expected_hashes):
        assert self.input_hashes(audio,model_name,vad_name)==expected_hashes
        output_dir.mkdir()
        self.calls.append(output_dir.name)
        p=output_dir
        with wave.open(str(audio),"rb") as f:d=f.getnframes()//16
        phrase="A repeated synthetic phrase."
        if p.name=="w002":
            rows=[(100,1000,"Parent prefix"),(2000,4000,phrase),(4000,6000,phrase),(6000,8000,phrase),(10000,11000,"Parent suffix")]
        elif "child" in p.name:
            rows=([(0,2000,phrase),(2000,4000,phrase),(4000,6000,phrase)] if self.fail_child else
                  [(100,2000,"Recovered synthetic text"),(2100,4500,"Another distinct statement")])
        else:rows=[(100, min(2000,d),f"Distinct words for {p.name}")]
        (p/"transcript.srt").write_text(srt(rows),encoding="utf-8")
        (p/"transcript.json").write_text('{"transcription":[]}',encoding="utf-8")
        (p/"stderr.log").write_text("auto-detected language: en (p = 0.9)",encoding="utf-8")
        pre={"hashes":expected_hashes,"profile":asdict(profile)}
        (p/"PRELAUNCH.json").write_text(json.dumps(pre),encoding="utf-8")
        r={**pre,"exit_code":0,"timed_out":False,"inference_passed":True,
           "engine":"CUDA","evidence":{"actual_gpu_selected":True},
           "output_sha256":{x.name:sha256_file(x) for x in p.iterdir()}}
        (p/"result.json").write_text(json.dumps(r),encoding="utf-8")
        return r

class HierarchyTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.audio=self.root/"source.wav";self.base=self.root/"baseline.srt"
        with wave.open(str(self.audio),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            w.writeframes(b"\x01\x00"*16000*40)
        phrase="A historical repeating sentence."
        self.base.write_text(srt([(0,1000,"Before"),(6000,12000,phrase),(12000,18000,phrase),(18000,24000,phrase),(35000,36000,"After")]),encoding="utf-8")
        self.windows=(RetryWindow(1,5000,17000),RetryWindow(2,16000,28000),RetryWindow(3,27000,34000))
        self.profile=DecodeProfile(native_json_full=True)
        self.policy=HierarchyPolicy(max_jobs=4,max_decode_ms=40000,max_wall_s=60,child_guard_ms=500,child_max_ms=8000)
    def run_case(self,adapter,policy=None,name="out",reused=None):
        return run_hierarchy(workspace=self.root,adapter=adapter,source=self.audio,baseline=self.base,output=self.root/name,
            windows=self.windows,required_span=(6000,24000),profile=self.profile,model_name="m",vad_name="v",
            expected_source_sha256=sha256_file(self.audio),expected_baseline_sha256=sha256_file(self.base),
            runtime_hashes=dict(model="fixture-model",vad="fixture-vad",binary="fixture-binary"),
            policy=policy or self.policy,reused=reused)
    def test_child_recovery_and_parent_continuation(self):
        a=Adapter();r=self.run_case(a)
        self.assertEqual(a.calls,["w001","w002","w002_child01","w003"])
        self.assertEqual(r["status"],"COMPLETE_PROVISIONAL_REVIEW_REQUIRED",r)
        self.assertEqual(r["charged_jobs"],4);self.assertEqual(r["charged_decode_ms"],38000)
        self.assertTrue(r["all_parent_windows_complete"]);self.assertFalse(r["automatic_promotion"])
        original=(self.root/"out/jobs/w002/transcript.srt").read_text()
        composed=(self.root/"out/w002_child_composed.provisional.srt").read_text()
        self.assertIn("A repeated synthetic phrase.",original)
        self.assertNotIn("A repeated synthetic phrase.",composed)
        self.assertIn("Parent prefix",composed);self.assertIn("Parent suffix",composed)
    def test_child_fails_closed(self):
        a=Adapter(True);r=self.run_case(a)
        self.assertEqual(a.calls,["w001","w002","w002_child01"])
        self.assertEqual(r["status"],"UNRESOLVED_FAIL_CLOSED")
        self.assertFalse((self.root/"out/provisional_full_timeline.srt").exists())
    def test_reserve_parent_job_budget(self):
        a=Adapter();r=self.run_case(a,replace(self.policy,max_jobs=3))
        self.assertEqual(a.calls,["w001","w002"])
        self.assertEqual(r["failure_type"],"TimeoutError")
        self.assertFalse(r["full_preview_written"])
    def test_reserve_parent_audio_budget(self):
        a=Adapter();r=self.run_case(a,replace(self.policy,max_decode_ms=35000))
        self.assertEqual(a.calls,["w001","w002"]);self.assertFalse(r["full_preview_written"])
    def test_reuse_verified_prefix_and_count(self):
        a=Adapter();self.run_case(a)
        old=self.root/"out";reuse={i:ReusedParent(old/"audio"/f"w{i:03d}.wav",old/"jobs"/f"w{i:03d}",
            sha256_file(old/"jobs"/f"w{i:03d}"/"result.json")) for i in (1,2)}
        b=Adapter();r=self.run_case(b,name="replay",reused=reuse)
        self.assertEqual(b.calls,["w002_child01","w003"])
        self.assertEqual(r["charged_jobs"],4);self.assertEqual(r["reused_jobs"],2)
        self.assertTrue(r["full_preview_written"],r);self.assertTrue(r["reused_artifacts_unchanged"])
        (old/"jobs/w001/transcript.srt").write_text("changed",encoding="utf-8")
        c=Adapter();r=self.run_case(c,name="tampered",reused=reuse)
        self.assertEqual(c.calls,[]);self.assertFalse(r["full_preview_written"])
    def test_reject_invalid_plan(self):
        self.windows=(RetryWindow(1,5000,17000),RetryWindow(2,18000,34000))
        with self.assertRaises(ValueError):self.run_case(Adapter())

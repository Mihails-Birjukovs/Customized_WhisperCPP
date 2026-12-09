"""Synthetic Stage28 tests, including no promotion on partial completion."""
import unittest,tempfile,wave,json
from dataclasses import replace
from pathlib import Path
import test_hierarchy as h
from adaptive_whisper.backend import DecodeProfile,sha256_file
from adaptive_whisper.hierarchy import HierarchyPolicy
from adaptive_whisper.hierarchical_regions import run_hierarchical_regions,main

class Escalating(h.Adapter):
    def run_once(self,audio,model_name,vad_name,output_dir,profile,timeout_s,expected_hashes):
        self.fail_child=output_dir.name.endswith("child01")
        return super().run_once(audio,model_name,vad_name,output_dir,profile,timeout_s,expected_hashes)

class EscalationTests(unittest.TestCase):
    setUp=h.HierarchyTests.setUp
    run_case=h.HierarchyTests.run_case
    def test_second_child_then_parent(self):
        a=Escalating()
        p=replace(self.policy,max_jobs=5,max_decode_ms=48000,child_escalations=((750,.4),))
        r=self.run_case(a,p)
        self.assertEqual(a.calls,["w001","w002","w002_child01","w002_child02","w003"])
        self.assertTrue(r["full_preview_written"],r)
        rows=r["parents"][1]["child_attempts"]
        self.assertEqual([x["status"] for x in rows],["REJECTED_RESIDUAL_PATHOLOGY","PROVISIONAL_REVIEW_REQUIRED"])
        self.assertEqual(r["charged_jobs"],5)
    def test_escalation_cannot_consume_reserved_parent(self):
        a=Escalating();r=self.run_case(a,replace(self.policy,child_escalations=((750,.4),)))
        self.assertEqual(a.calls,["w001","w002","w002_child01"])
        self.assertFalse(r["full_preview_written"])
    def test_duplicate_strategy_rejected(self):
        with self.assertRaises(ValueError):replace(self.policy,child_escalations=((500,.2),))

class MultiTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.audio=self.root/"source.wav";self.base=self.root/"base.srt"
        with wave.open(str(self.audio),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            w.writeframes(b"\x01\x00"*16000*40)
        a="The first historical phrase repeated."
        b="A different historical repetition here."
        self.base.write_text(h.srt([(0,1000,"Start"),(3000,5000,a),(5000,7000,a),(7000,9000,a),
          (12000,14000,"Between"),(24000,26000,b),(26000,28000,b),(28000,30000,b),
          (35000,37000,"Finish")]),encoding="utf-8")
    def run_case(self,adapter,jobs=2,regions=2):
        return run_hierarchical_regions(workspace=self.root,adapter=adapter,source=self.audio,baseline=self.base,output=self.root/"out",
            profile=DecodeProfile(),model_name="m",vad_name="v",expected_source_sha256=sha256_file(self.audio),
            expected_baseline_sha256=sha256_file(self.base),runtime_hashes=dict(model="fixture-model",vad="fixture-vad",binary="fixture-binary"),
            policy=HierarchyPolicy(max_jobs=jobs,max_decode_ms=20000,max_wall_s=60),window_ms=12000,overlap_ms=1000,padding_ms=1000,max_regions=regions)
    def test_all_regions_compose(self):
        a=h.Adapter();r=self.run_case(a)
        self.assertEqual(r["status"],"COMPLETE_PROVISIONAL_REVIEW_REQUIRED",r)
        self.assertEqual(r["charged_jobs"],2)
        self.assertEqual(len(r["regions"]),2);self.assertTrue(r["full_preview_written"])
        self.assertFalse((self.root/"out/region_001/provisional_full_timeline.srt").exists())
    def test_global_budget_defers_before_decoding(self):
        a=h.Adapter();r=self.run_case(a,jobs=1)
        self.assertEqual(a.calls,[]);self.assertEqual(r["status"],"DEFERRED_INCOMPLETE_GLOBAL_PLAN")
    def test_region_limit_defers_before_decoding(self):
        a=h.Adapter();r=self.run_case(a,regions=1)
        self.assertEqual(a.calls,[]);self.assertFalse(r["full_preview_written"])
    def test_second_region_failure_no_full_preview(self):
        class FailSecond(h.Adapter):
            def run_once(self,*args,**kwargs):
                r=super().run_once(*args,**kwargs)
                out=args[3]
                if "region_002" in str(out):
                    p=out/"result.json";r["inference_passed"]=False
                    p.write_text(json.dumps(r),encoding="utf-8")
                return r
        a=FailSecond();r=self.run_case(a)
        self.assertEqual(r["charged_jobs"],2);self.assertFalse(r["full_preview_written"])
        self.assertEqual(r["status"],"UNRESOLVED_FAIL_CLOSED")
    def test_cli_requires_explicit_opt_in(self):
        with self.assertRaises(SystemExit) as e:main(["--workspace",str(self.root),"--manifest",str(self.root/"missing.json")])
        self.assertEqual(e.exception.code,2)

class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.audio=self.root/"source.wav";self.primary=self.root/"primary.srt"
        with wave.open(str(self.audio),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            w.writeframes(b"\x01\x00"*16000*40)
        self.primary.write_text(h.srt([(0,1000,"Earlier"),(19000,21000,"Old boundary caption"),
                                        (38000,39000,"Later")]),encoding="utf-8")
    def test_fixed_ownership_and_shared_budget(self):
        from adaptive_whisper.boundary_context import BoundaryProbePolicy,run_boundary_probes
        class Centered(h.Adapter):
            def run_once(self,audio,model_name,vad_name,output_dir,profile,timeout_s,expected_hashes):
                r=super().run_once(audio,model_name,vad_name,output_dir,profile,timeout_s,expected_hashes)
                with wave.open(str(audio),"rb") as f:mid=f.getnframes()//32
                p=output_dir/"transcript.srt"
                p.write_text(h.srt([(mid-800,mid+800,"Distinct synthetic boundary statement")]),encoding="utf-8")
                r["output_sha256"]["transcript.srt"]=sha256_file(p)
                (output_dir/"result.json").write_text(json.dumps(r),encoding="utf-8")
                return r
        for jobs in (1,2):
            a=Centered();r=run_boundary_probes(workspace=self.root,adapter=a,source=self.audio,primary=self.primary,
                output=self.root/("out"+str(jobs)),centers_ms=(20000,),profile=DecodeProfile(),model_name="m",vad_name="v",
                expected_source_sha256=sha256_file(self.audio),expected_primary_sha256=sha256_file(self.primary),
                runtime_hashes=dict(model="fixture-model",vad="fixture-vad",binary="fixture-binary"),
                policy=BoundaryProbePolicy(max_jobs=jobs))
            self.assertEqual(r["charged_jobs"],jobs)
            self.assertEqual([x["ownership_ms"] for x in r["candidates"]],[(17000,23000)]*2)
            self.assertEqual(r["candidates"][0]["status"],"SEPARATE_REVIEW_CANDIDATE",r)
            self.assertEqual(r["candidates"][1]["status"],"DEFERRED_BUDGET" if jobs==1 else "SEPARATE_REVIEW_CANDIDATE")
            self.assertFalse(r["automatic_promotion"])
            self.assertIn("Old boundary caption",self.primary.read_text())

from pathlib import Path
import tempfile,unittest,wave
import test_controller as tc
from adaptive_whisper.backend import DecodeProfile
from adaptive_whisper.controller import AdaptivePolicy,RetryStrategy,run_adaptive
from adaptive_whisper.candidate_review import CandidateReviewPolicy,language_evidence,language_review,energy_review

def row(j,lang,p=None):
    text="" if lang is None else f"auto-detected language: {lang} (p = {p})"
    return {"job":j,"source_start_ms":(j-1)*1000,"source_end_ms":j*1000,
            "language_evidence":language_evidence(text,"auto")}

class CandidateReviewTests(unittest.TestCase):
    def test_native_detection(self):
        self.assertEqual(language_evidence("auto-detected language: lv (p = 0.97)","auto")["probability"],.97)
        self.assertEqual(language_evidence("","lv")["kind"],"explicit_constraint_not_detection")
        self.assertEqual(language_evidence("","auto")["kind"],"missing_or_ambiguous")
        self.assertEqual(language_evidence("auto-detected language: lv (p = 1.2)","auto")["kind"],"invalid")

    def test_conflict_retry_proposal_only(self):
        r=language_review([row(1,"lt",.21),row(2,"lv",.97)],CandidateReviewPolicy(expected_language="lv"))
        self.assertEqual({x["code"] for x in r["findings"]},{"LOW_LANGUAGE_CONFIDENCE","EXPECTED_LANGUAGE_CONFLICT","ADJACENT_LANGUAGE_CHANGE_REVIEW"})
        self.assertEqual(len(r["retry_proposals"]),1)
        self.assertEqual(r["retry_proposals"][0]["language"],"lv")
        self.assertTrue(r["no_automatic_language_forcing"])

    def test_multilingual_not_automatically_forced(self):
        r=language_review([row(1,"lv",.95),row(2,"ru",.92)],CandidateReviewPolicy())
        self.assertEqual(r["retry_proposals"],[])
        self.assertEqual(r["findings"][0]["code"],"ADJACENT_LANGUAGE_CHANGE_REVIEW")

    def test_missing_and_duplicate_language_evidence(self):
        r=language_review([row(1,None)],CandidateReviewPolicy(expected_language="lv"))
        self.assertEqual(r["findings"][0]["code"],"LANGUAGE_EVIDENCE_UNAVAILABLE")
        self.assertEqual(r["retry_proposals"],[])
        self.assertEqual(language_evidence("auto-detected language: lv (p = 0.9)\nauto-detected language: ru (p = 0.8)","auto")["kind"],"missing_or_ambiguous")

    def test_energy_guard(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"audio.wav"
            with wave.open(str(p),"wb") as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
                w.writeframes((1000).to_bytes(2,"little",signed=True)*16000*4)
            base=tc.synthetic_cues([(0,4000,"Existing words")])
            new=tc.synthetic_cues([(0,1000,"Candidate")])
            r=energy_review(p,base,new,4000,((0,4000),),CandidateReviewPolicy())
            self.assertIn("ENERGY_COVERAGE_WORSENING_FULL_SOURCE",r["flags"])
            self.assertTrue(r["not_speech_truth"])
            self.assertEqual(energy_review(p,base,new,4000,((0,4000),),CandidateReviewPolicy(max_energy_source_ms=1000))["status"],"DEFERRED_SOURCE_DURATION_LIMIT")

    def test_controller_opt_in_no_extra_native_jobs(self):
        class Fake(tc.FakeAdapter):
            def run_once(self,audio,model_name,vad_name,output_dir,profile,timeout_s=600):
                result=super().run_once(audio,model_name,vad_name,output_dir,profile,timeout_s)
                (output_dir/"stderr.log").write_text("auto-detected language: lt (p = 0.21)",encoding="utf-8")
                return result
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); audio=p/"audio.wav"; hist=p/"baseline.srt"
            with wave.open(str(audio),"wb") as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b"\x01\x00"*16000*10)
            hist.write_text(tc.synthetic_cues([(0,2000,"The decoder repeats this distinctive phrase."),(2000,4000,"The decoder repeats this distinctive phrase."),(4000,6000,"The decoder repeats this distinctive phrase.")]),encoding="utf-8")
            fake=Fake()
            policy=AdaptivePolicy(strategies=(RetryStrategy("review",8000,0,0,0,1),),max_attempts=1,max_total_jobs=1,max_total_decode_ms=10000,candidate_review=CandidateReviewPolicy(expected_language="lv",energy_review=False))
            r=run_adaptive(p,fake,audio,hist,False,p/"new","m.bin","v.bin",DecodeProfile(),policy)
            self.assertEqual(r["status"],"PATHOLOGY_CLEARED_CANDIDATE_REVIEW_REQUIRED")
            self.assertIn("EXPECTED_LANGUAGE_CONFLICT",r["candidate_review"]["flags"])
            self.assertEqual(len(r["candidate_review"]["language"]["retry_proposals"]),1)
            self.assertEqual(r["native_jobs_executed"],1)
            self.assertEqual(fake.calls[0]["profile"].language,"auto")
            self.assertFalse(r["candidate_review"]["automatic_promotion"])

    def test_multi_region_review_flags_survive_parent_composition(self):
        import test_regions as tr
        from adaptive_whisper.regions import run_adaptive_regions
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); audio=p/"audio.wav"; hist=p/"baseline.srt"
            with wave.open(str(audio),"wb") as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
                w.writeframes(b"\x01\x00"*16000*30)
            a="First synthetic repeating phrase of sufficient length."
            b="Second synthetic repeating phrase of sufficient length."
            hist.write_text(tr.srt([(0,2000,a),(2000,4000,a),(4000,6000,a),
                                    (18000,20000,b),(20000,22000,b),(22000,24000,b)]),encoding="utf-8")
            from dataclasses import replace
            policy=AdaptivePolicy(strategies=(RetryStrategy("review",8000,0,0,0,1),),
                  max_regions=2,max_attempts=1,max_total_jobs=2,max_total_decode_ms=30000,
                  compose_full_timeline_preview=True,
                  candidate_review=CandidateReviewPolicy(energy_review=False))
            for compose in (True,False):
                fake=tr.FakeAdapter()
                r=run_adaptive_regions(p,fake,audio,hist,False,p/("multi" if compose else "local"),
                       "m.bin","v.bin",DecodeProfile(),replace(policy,compose_full_timeline_preview=compose))
                self.assertEqual(r["consumed_native_jobs"],2)
                self.assertEqual(r["regions_structurally_cleared"],2)
                self.assertFalse(r["auto_release_authorized"])
                self.assertTrue(all("LANGUAGE_EVIDENCE_UNAVAILABLE" in x["candidate_review"]["flags"] for x in r["regions"]))
                if compose:
                    self.assertIn("LANGUAGE_EVIDENCE_UNAVAILABLE",r["full_timeline"]["candidate_review_flags"])
                    self.assertNotIn("REMAINING_OUTPUT_PATHOLOGIES",r["full_timeline"]["candidate_review_flags"])
                    self.assertEqual(r["status"],"ALL_REGIONS_FULL_TIMELINE_REVIEW_REQUIRED")
                else:
                    self.assertEqual(r["status"],"ALL_REGIONS_CANDIDATE_REVIEW_REQUIRED")

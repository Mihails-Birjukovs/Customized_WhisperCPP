"""Bounded context-only boundary probes; preserve the primary candidate.

Each context width uses the same fixed ownership interval. Native captions
retain their source timestamps and text. Structural and energy diagnostics
cannot establish speech accuracy; no candidate is automatically selected.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import time
from .backend import ensure_inside,sha256_file
from .controller import detect_pathologies,_source_pcm16,_exact_window,DetectionPolicy
from .recovery import RetryWindow
from .hierarchy import _verified_receipt,_cues,_shift,_sha,_write,_text
from .full_timeline import assemble_full_timeline
from .candidate_review import CandidateReviewPolicy,energy_review,language_evidence

@dataclass(frozen=True)
class BoundaryProbePolicy:
    ownership_half_ms:int=3000
    context_halves_ms:tuple[int,...]=(8000,15000)
    max_jobs:int=4
    max_decode_ms:int=100000
    max_wall_s:int=180
    timeout_s:int=60
    detection:DetectionPolicy=DetectionPolicy()
    def __post_init__(self):
        if (min(self.ownership_half_ms,self.max_jobs,self.max_decode_ms,self.max_wall_s,self.timeout_s)<1
            or not self.context_halves_ms or len(self.context_halves_ms)>3
            or tuple(sorted(set(self.context_halves_ms)))!=self.context_halves_ms
            or any(x<=self.ownership_half_ms or x>60000 for x in self.context_halves_ms)):
            raise ValueError("Invalid bounded boundary probe policy")

def run_boundary_probes(*,workspace,adapter,source,primary,output,centers_ms,profile,
        model_name,vad_name,expected_source_sha256,expected_primary_sha256,runtime_hashes,
        policy=BoundaryProbePolicy()):
    begin=time.perf_counter();deadline=begin+policy.max_wall_s
    source=ensure_inside(source,workspace);primary=ensure_inside(primary,workspace)
    parent=ensure_inside(output.parent,workspace)
    if output.exists() or output.resolve().parent!=parent:raise ValueError("Unsafe output")
    if sha256_file(source)!=expected_source_sha256 or sha256_file(primary)!=expected_primary_sha256:
        raise ValueError("Frozen inputs mismatch")
    _,duration=_source_pcm16(source);base=primary.read_text(encoding="utf-8-sig")
    _cues(base,duration)
    if set(runtime_hashes)!={"model","vad","binary"} or adapter.input_hashes(source,model_name,vad_name)!=dict(runtime_hashes,audio=expected_source_sha256):
        raise ValueError("Runtime mismatch")
    centers=tuple(centers_ms)
    if not centers or len(set(centers))!=len(centers) or any(type(c) is not int or not 0<c<duration for c in centers):
        raise ValueError("Invalid boundary centers")
    plans=[]
    for c in centers:
        own=(max(0,c-policy.ownership_half_ms),min(duration,c+policy.ownership_half_ms))
        for half in policy.context_halves_ms:
            a,b=max(0,c-half),min(duration,c+half)
            plans.append({"center_ms":c,"ownership_ms":own,"context_half_ms":half,"decoded_ms":[a,b]})
    output.mkdir(exist_ok=False);(output/"audio").mkdir();(output/"jobs").mkdir()
    report={"schema":"whispercpp/contextual-boundary-probes/v1","policy":asdict(policy),
        "source_sha256":expected_source_sha256,"primary_sha256":expected_primary_sha256,
        "plans":plans,"candidates":[],"charged_jobs":0,"charged_decode_ms":0,"automatic_promotion":False}
    _write(output/"FROZEN_BOUNDARY_PLAN.json",report)
    profile=replace(profile,native_json_full=True)
    for i,plan in enumerate(plans,1):
        row={**plan,"status":"NOT_EXECUTED"};report["candidates"].append(row)
        a,b=plan["decoded_ms"];lo,hi=plan["ownership_ms"];span=b-a
        if (report["charged_jobs"]>=policy.max_jobs or report["charged_decode_ms"]+span>policy.max_decode_ms
            or deadline-time.perf_counter()<1):
            row["status"]="DEFERRED_BUDGET";continue
        tag=f"probe_{i:03d}";wav=output/"audio"/(tag+".wav");target=output/"jobs"/tag
        try:
            h=_exact_window(source,wav,RetryWindow(1,a,b))
            expected=dict(runtime_hashes,audio=h)
            if adapter.input_hashes(wav,model_name,vad_name)!=expected:raise ValueError("Runtime prelaunch mismatch")
            left=int(deadline-time.perf_counter())
            if left<1:raise TimeoutError("Deadline exhausted")
            report["charged_jobs"]+=1;report["charged_decode_ms"]+=span
            adapter.run_once(wav,model_name,vad_name,target,profile,timeout_s=min(left,policy.timeout_s),expected_hashes=expected)
            raw,receipt,quality=_verified_receipt(target,wav,expected,profile)
            _cues(raw,span)
            triggers=detect_pathologies(raw,span,policy=policy.detection)
            row.update(native_receipt_sha256=sha256_file(target/"result.json"),native_srt_sha256=sha256_file(target/"transcript.srt"),
                json_quality=quality,raw_triggers=[asdict(t) for t in triggers],
                language=language_evidence((target/"stderr.log").read_text(encoding="utf-8",errors="replace"),profile.language))
            if triggers:row["status"]="REJECTED_NATIVE_PATHOLOGY";continue
            shifted=_shift(raw,a,span)
            full,ledger=assemble_full_timeline(base,shifted,original_duration_ms=duration,repaired_audio_window_ms=(lo,hi))
            remain=detect_pathologies(full,duration,policy=policy.detection)
            row.update(hazards=ledger["hazards_count"],hazard_codes=[x["code"] for x in ledger["hazards"]],
                       residual_triggers=[asdict(t) for t in remain],candidate_sha256=_sha(full))
            _write(output/(tag+".ledger.json"),ledger)
            _text(output/(tag+".provisional.srt"),full)
            if remain:row["status"]="REJECTED_COMPOSED_PATHOLOGY";continue
            row["energy"]=energy_review(source,base,full,duration,((lo,hi),),CandidateReviewPolicy(),deadline=deadline)
            row["status"]="SEPARATE_REVIEW_CANDIDATE"
        except (ValueError,TypeError,KeyError,OSError) as exc:
            row.update(status="FAILED_REVIEW_REQUIRED",failure_type=type(exc).__name__)
    if sha256_file(source)!=expected_source_sha256 or sha256_file(primary)!=expected_primary_sha256:
        report["status"]="SOURCE_CHANGED_INVALIDATE_ALL"
    else:report["status"]="COMPARISON_COMPLETE_REVIEW_ONLY"
    report["wall_s"]=round(time.perf_counter()-begin,3)
    _write(output/"boundary_probe_ledger.json",report)
    return report

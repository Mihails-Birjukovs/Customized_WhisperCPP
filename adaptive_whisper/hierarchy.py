"""Opt-in depth-one hierarchical recovery; no automatic release.

Parent plan is fixed before decoding. A failed, otherwise valid parent may
receive one targeted child retry. Parent and child native artifacts are immutable.
Every native job (including verified reused receipts) is charged to shared limits.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from pathlib import Path
import hashlib,json,time
from .backend import DecodeProfile,ensure_inside,sha256_file
from .controller import DetectionPolicy,detect_pathologies,_exact_window,_source_pcm16
from .native_json import prepare_lossless_canonical
from .recovery import RetryWindow
from .diagnostics import parse_srt
from .stitch import merge_windows,fmt
from .full_timeline import assemble_full_timeline
from .candidate_review import CandidateReviewPolicy,energy_review,language_evidence

@dataclass(frozen=True)
class HierarchyPolicy:
    max_jobs:int=8
    max_decode_ms:int=650000
    max_wall_s:int=300
    timeout_s:int=90
    child_guard_ms:int=3000
    child_max_ms:int=60000
    child_temperature:float=.2
    detection:DetectionPolicy=DetectionPolicy()
    def __post_init__(self):
        if (min(self.max_jobs,self.max_decode_ms,self.max_wall_s,self.timeout_s,self.child_max_ms)<1
            or self.child_guard_ms<0 or not 0<=self.child_temperature<=1):
            raise ValueError("Invalid hierarchy policy")

@dataclass(frozen=True)
class ReusedParent:
    audio:Path
    job_dir:Path
    receipt_sha256:str

def _read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def _write(p,v):
    with p.open("x",encoding="utf-8") as f:json.dump(v,f,indent=2,ensure_ascii=True)
def _text(p,s):
    with p.open("xb") as f:f.write(s.encode("utf-8"))
def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
def _cues(s,duration):
    c=parse_srt(s)
    if not c or any(not 0<=x.start_ms<x.end_ms<=duration+100 for x in c):
        raise ValueError("Empty or out-of-clock cue set")
    if any(a.start_ms>b.start_ms for a,b in zip(c,c[1:])):
        raise ValueError("Regressing cue order")
    return c
def _shift(s,delta,duration):
    return "".join(f"{i}\n{fmt(c.start_ms+delta)} --> {fmt(c.end_ms+delta)}\n{c.text}\n\n"
        for i,c in enumerate(_cues(s,duration),1))

def _verified_receipt(directory,audio,expected,profile):
    r=_read(directory/"result.json")
    if r.get("hashes")!=expected or r.get("profile")!=asdict(profile):
        raise ValueError("Native input/profile receipt mismatch")
    if expected["audio"]!=sha256_file(audio):
        raise ValueError("Audio receipt mismatch")
    hashes=r.get("output_sha256",{})
    required={"PRELAUNCH.json","transcript.srt","transcript.json","stderr.log"}
    if not required<=set(hashes) or any(Path(n).name!=n or not (directory/n).is_file()
          or sha256_file(directory/n)!=h for n,h in hashes.items()):
        raise ValueError("Native output receipt mismatch")
    pre=_read(directory/"PRELAUNCH.json")
    if pre.get("hashes")!=expected or pre.get("profile")!=asdict(profile):
        raise ValueError("Prelaunch receipt mismatch")
    if (r.get("exit_code")!=0 or r.get("timed_out") is not False
        or r.get("inference_passed") is not True):
        raise ValueError("Native inference failed")
    if r.get("engine")=="CUDA" and r.get("evidence",{}).get("actual_gpu_selected") is not True:
        raise ValueError("CUDA evidence absent")
    native=(directory/"transcript.json").read_bytes()
    try:
        json.loads(native.decode("utf-8-sig",errors="strict"))
        quality="strict_native_valid"
    except (UnicodeError,json.JSONDecodeError):
        prepare_lossless_canonical(native)
        quality="reversible_token_fragment_verified_in_memory"
    return (directory/"transcript.srt").read_text(encoding="utf-8-sig",errors="strict"),r,quality

def run_hierarchy(*,workspace:Path,adapter,source:Path,baseline:Path,output:Path,
        windows:tuple[RetryWindow,...],required_span:tuple[int,int],
        profile:DecodeProfile,model_name:str,vad_name:str,
        expected_source_sha256:str,expected_baseline_sha256:str,runtime_hashes:dict,
        policy:HierarchyPolicy=HierarchyPolicy(),reused:dict[int,ReusedParent]|None=None,
        historical_wall_s:float=0.)->dict:
    """One bounded child per eligible failed parent; explicit replay or fresh mode.

    Historical elapsed time is charged to the cumulative wall allowance, while
    wall time for this invocation is measured independently. Reused jobs must
    form a contiguous prefix and have verified exact crop and native receipts.
    """
    begin=time.perf_counter()
    if not 0<=historical_wall_s<policy.max_wall_s:raise ValueError("Invalid historical wall charge")
    deadline=begin+policy.max_wall_s-historical_wall_s
    source=ensure_inside(source,workspace);baseline=ensure_inside(baseline,workspace)
    ensure_inside(output.parent,workspace)
    if output.exists():raise FileExistsError(output)
    if sha256_file(source)!=expected_source_sha256 or sha256_file(baseline)!=expected_baseline_sha256:
        raise ValueError("Original source mismatch")
    _,duration=_source_pcm16(source)
    if set(runtime_hashes)!={"model","vad","binary"}:raise ValueError("Incomplete runtime identity")
    if adapter.input_hashes(source,model_name,vad_name)!=dict(runtime_hashes,audio=expected_source_sha256):
        raise ValueError("Runtime identity mismatch")
    if not windows or tuple(w.job for w in windows)!=tuple(range(1,len(windows)+1)):
        raise ValueError("Invalid parent plan")
    a,b=required_span
    if not 0<=windows[0].global_start_ms<=a<b<=windows[-1].global_end_ms<=duration:
        raise ValueError("Plan does not cover required source interval")
    for i,w in enumerate(windows):
        if not 0<=w.global_start_ms<w.global_end_ms<=duration:raise ValueError("Parent outside source")
        if i and not windows[i-1].global_start_ms<w.global_start_ms<windows[i-1].global_end_ms<w.global_end_ms:
            raise ValueError("Parent plan must progress with overlap")
    old=reused or {}
    if set(old)!=set(range(1,len(old)+1)) or len(old)>len(windows):
        raise ValueError("Reuse must be contiguous parent prefix")
    if len(windows)>policy.max_jobs or sum(w.duration_ms for w in windows)>policy.max_decode_ms:
        raise ValueError("Parent plan exceeds cumulative budget")
    profile=replace(profile,native_json_full=True)
    output.mkdir(exist_ok=False);(output/"audio").mkdir();(output/"jobs").mkdir()
    report={"schema":"whispercpp/hierarchical-recovery/v1","status":"UNRESOLVED",
        "policy":asdict(policy),"parent_plan":[asdict(w) for w in windows],
        "required_span_ms":[a,b],"source_duration_ms":duration,"source_sha256":expected_source_sha256,
        "baseline_sha256":expected_baseline_sha256,"historical_wall_s_charged":historical_wall_s,
        "charged_jobs":len(old),"charged_decode_ms":sum(w.duration_ms for w in windows[:len(old)]),
        "reused_jobs":len(old),"new_jobs":0,"parents":[],"full_preview_written":False,
        "automatic_promotion":False,"human_accuracy_verified":False}
    selected=[];original_receipts=[]
    base=baseline.read_text(encoding="utf-8-sig")
    def remaining():return int(deadline-time.perf_counter())
    def execute(w,tag,p,*,reserve_jobs=0,reserve_ms=0):
        if (remaining()<1 or report["charged_jobs"]+1+reserve_jobs>policy.max_jobs
            or report["charged_decode_ms"]+w.duration_ms+reserve_ms>policy.max_decode_ms):
            raise TimeoutError("Shared budget or required parent reservation exhausted")
        clip=output/"audio"/(tag+".wav")
        h=_exact_window(source,clip,w)
        target=output/"jobs"/tag
        expected=dict(runtime_hashes,audio=h)
        if adapter.input_hashes(clip,model_name,vad_name)!=expected:
            raise ValueError("Child/parent preflight identity mismatch")
        if remaining()<1:raise TimeoutError("Wall budget exhausted before launch")
        report["charged_jobs"]+=1;report["new_jobs"]+=1;report["charged_decode_ms"]+=w.duration_ms
        adapter.run_once(clip,model_name,vad_name,target,p,
             timeout_s=min(policy.timeout_s,remaining()),expected_hashes=expected)
        s,r,q=_verified_receipt(target,clip,expected,p)
        return s,r,q,target,clip
    try:
        for i,w in enumerate(windows):
            if remaining()<1:raise TimeoutError("Wall budget exhausted")
            row={"job":w.job,"source_interval_ms":[w.global_start_ms,w.global_end_ms],
                 "status":"UNRESOLVED","reused":w.job in old}
            report["parents"].append(row)
            if w.job in old:
                item=old[w.job];clip=ensure_inside(item.audio,workspace)
                directory=ensure_inside(item.job_dir,workspace)
                rp=directory/"result.json"
                if sha256_file(rp)!=item.receipt_sha256:raise ValueError("Reused receipt changed")
                expected_crop=output/"audio"/f"verify_w{w.job:03d}.wav"
                h=_exact_window(source,expected_crop,w)
                if h!=sha256_file(clip):raise ValueError("Reused source crop differs")
                s,r,q=_verified_receipt(directory,clip,dict(runtime_hashes,audio=h),profile)
                original_receipts.append((rp,item.receipt_sha256,directory,r["output_sha256"],clip,h))
            else:
                s,r,q,directory,clip=execute(w,f"w{w.job:03d}",profile)
            _cues(s,w.duration_ms)
            triggers=detect_pathologies(s,w.duration_ms,policy=policy.detection)
            row.update(native_receipt_sha256=sha256_file(directory/"result.json"),
                       native_srt_sha256=sha256_file(directory/"transcript.srt"),json_quality=q,
                       native_language=language_evidence((directory/"stderr.log").read_text(encoding="utf-8",errors="replace"),profile.language),
                       detected=[asdict(t) for t in triggers])
            if triggers:
                if any(t.kind not in ("micro_loop","long_loop") for t in triggers):
                    raise ValueError("Non-repetition parent failure not eligible for child")
                lo=max(0,min(t.start_ms for t in triggers)-policy.child_guard_ms)
                hi=min(w.duration_ms,max(t.end_ms for t in triggers)+policy.child_guard_ms)
                if hi-lo>policy.child_max_ms or hi<=lo or (lo==0 and hi==w.duration_ms):
                    raise ValueError("Child scope not strictly localized")
                child=RetryWindow(1,w.global_start_ms+lo,w.global_start_ms+hi)
                # Reserve all not-yet-executed parent windows; child cannot consume their budget.
                future=[z for z in windows[i+1:] if z.job not in old]
                row["child"]={"source_interval_ms":[child.global_start_ms,child.global_end_ms],
                              "status":"NOT_EXECUTED"}
                cp=replace(profile,temperature=policy.child_temperature)
                cs,cr,cq,cd,ca=execute(child,f"w{w.job:03d}_child01",cp,
                    reserve_jobs=len(future),reserve_ms=sum(z.duration_ms for z in future))
                row["child"].update(native_receipt_sha256=sha256_file(cd/"result.json"),
                    native_srt_sha256=sha256_file(cd/"transcript.srt"),json_quality=cq,
                    native_language=language_evidence((cd/"stderr.log").read_text(encoding="utf-8",errors="replace"),cp.language))
                _cues(cs,child.duration_ms)
                ct=detect_pathologies(cs,child.duration_ms,policy=policy.detection)
                row["child"]["detected"]=[asdict(t) for t in ct]
                if ct:
                    row["child"]["status"]="REJECTED_RESIDUAL_PATHOLOGY";raise ValueError("Child pathology remains")
                shifted=_shift(cs,lo,child.duration_ms)
                candidate,ledger=assemble_full_timeline(s,shifted,original_duration_ms=w.duration_ms,
                                                        repaired_audio_window_ms=(lo,hi))
                _cues(candidate,w.duration_ms)
                remain=detect_pathologies(candidate,w.duration_ms,policy=policy.detection)
                _text(output/f"w{w.job:03d}_child_composed.provisional.srt",candidate)
                _write(output/f"w{w.job:03d}_child_composed.ledger.json",ledger)
                row["child"].update(composed_sha256=_sha(candidate),hazards=ledger["hazards_count"],
                                    residual_detected=[asdict(t) for t in remain])
                if remain:
                    row["child"]["status"]="REJECTED_COMPOSED_PATHOLOGY";raise ValueError("Parent composition pathology remains")
                # Parent/child language differences remain explicit review evidence.
                row["child"]["energy"]=energy_review(clip,s,candidate,w.duration_ms,((lo,hi),),
                    CandidateReviewPolicy(),deadline=deadline)
                row["child"]["status"]="PROVISIONAL_REVIEW_REQUIRED"
                s=candidate
            row["status"]="PROVISIONAL_PARENT_COMPLETE"
            row["selected_srt_text_sha256"]=_sha(s)
            selected.append(s)
        if len(selected)!=len(windows):raise ValueError("Incomplete parent coverage")
        joined=merge_windows(windows,tuple(selected))
        _cues(joined.text_srt,duration)
        if detect_pathologies(joined.text_srt,duration,policy=policy.detection):
            raise ValueError("Joined recovery pathology remains")
        full,ledger=assemble_full_timeline(base,joined.text_srt,original_duration_ms=duration,
            repaired_audio_window_ms=(windows[0].global_start_ms,windows[-1].global_end_ms))
        remaining_triggers=detect_pathologies(full,duration,policy=policy.detection)
        if remaining_triggers:raise ValueError("Full timeline pathology remains")
        energy=energy_review(source,base,full,duration,
            ((windows[0].global_start_ms,windows[-1].global_end_ms),),
            CandidateReviewPolicy(),deadline=deadline)
        if remaining()<0:raise TimeoutError("Wall deadline exhausted before composition")
        for rp,h,d,hashes,clip,ch in original_receipts:
            if sha256_file(rp)!=h or sha256_file(clip)!=ch or any(sha256_file(d/n)!=v for n,v in hashes.items()):
                raise ValueError("Reused artifact changed during run")
        if sha256_file(source)!=expected_source_sha256 or sha256_file(baseline)!=expected_baseline_sha256:
            raise ValueError("Original changed during run")
        if time.perf_counter()>deadline:raise TimeoutError("Deadline exceeded before preview")
        _write(output/"joined_recovery_ledger.json",{"boundaries":joined.boundaries,"conflicts":joined.conflicts,
            "selected_cues":[{"source_parent_job":c.source_job,"start_ms":c.start_ms,"end_ms":c.end_ms,
                "text_sha256":_sha(c.text)} for c in joined.segments]})
        _write(output/"full_timeline_ledger.json",ledger)
        _text(output/"provisional_full_timeline.srt",full)
        report.update(status="COMPLETE_PROVISIONAL_REVIEW_REQUIRED",full_preview_written=True,
            preview_sha256=_sha(full),join_conflicts=list(joined.conflicts),
            full_hazards=ledger["hazards_count"],energy=energy,
            residual_output_triggers=0,reused_artifacts_unchanged=True)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        report["status"]="UNRESOLVED_FAIL_CLOSED"
        report["failure_type"]=type(exc).__name__
        report["failure_reason"]=str(exc) if isinstance(exc,(ValueError,TimeoutError)) else type(exc).__name__
    report["new_wall_s"]=round(time.perf_counter()-begin,3)
    report["cumulative_wall_s"]=round(historical_wall_s+report["new_wall_s"],3)
    report["all_parent_windows_complete"]=len(selected)==len(windows)
    _write(output/"hierarchy_decision_ledger.json",report)
    return report

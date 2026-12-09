"""Experimental fresh multi-region hierarchical recovery and explicit CLI.

The existing adaptive controller remains unchanged. This route preplans all
regions and reserves future parent work before admitting optional child jobs.
"""
from __future__ import annotations
from dataclasses import asdict,replace
from pathlib import Path
import argparse,json,time
from .backend import DecodeProfile,WhisperCppAdapter,Engine,ensure_inside,sha256_file
from .controller import detect_pathologies,_source_pcm16
from .diagnostics import RepetitionCandidate
from .regions import plan_regions
from .recovery import RetryPolicy,plan_retries
from .hierarchy import HierarchyPolicy,run_hierarchy,_write,_text,_sha
from .multi_timeline import RecoveryReplacement,assemble_multi_timeline
from .candidate_review import CandidateReviewPolicy,energy_review

def run_hierarchical_regions(*,workspace,adapter,source,baseline,output,
        profile,model_name,vad_name,expected_source_sha256,expected_baseline_sha256,
        runtime_hashes,policy=HierarchyPolicy(),window_ms=120000,overlap_ms=6000,
        padding_ms=3000,max_regions=4):
    begin=time.perf_counter();deadline=begin+policy.max_wall_s
    source=ensure_inside(source,workspace);baseline=ensure_inside(baseline,workspace)
    parent=ensure_inside(output.parent,workspace)
    if output.exists() or output.resolve().parent!=parent:raise ValueError("Unsafe output")
    if max_regions<1 or padding_ms<0:raise ValueError("Invalid region bounds")
    if sha256_file(source)!=expected_source_sha256 or sha256_file(baseline)!=expected_baseline_sha256:
        raise ValueError("Frozen source mismatch")
    _,duration=_source_pcm16(source);base=baseline.read_text(encoding="utf-8-sig")
    detected=detect_pathologies(base,duration,policy=policy.detection)
    # Group overlapping padded ownership intervals before decoding.
    regions=plan_regions(detected,duration,guard_ms=2*padding_ms)
    if any(t.kind not in ("long_loop","micro_loop") for t in detected):
        raise ValueError("Only confirmed repetition triggers eligible for this experimental route")
    plans=[]
    for r in regions:
        end=min(r.end_ms,duration)
        p=plan_retries(RepetitionCandidate(r.start_ms,end,1,0,end-r.start_ms),duration,
            RetryPolicy(window_ms=window_ms,overlap_ms=overlap_ms,lead_ms=padding_ms,
            tail_ms=padding_ms,max_jobs=policy.max_jobs,max_audio_ms=policy.max_decode_ms))
        plans.append(p)
    counts=[len(p.windows) for p in plans];costs=[sum(w.duration_ms for w in p.windows) for p in plans]
    output.mkdir(exist_ok=False)
    report={"schema":"whispercpp/hierarchical-regions/v1","status":"NOT_EXECUTED",
        "source_sha256":expected_source_sha256,"baseline_sha256":expected_baseline_sha256,
        "duration_ms":duration,"policy":asdict(policy),"detected":[asdict(t) for t in detected],
        "plans":[asdict(p) for p in plans],"regions":[],"charged_jobs":0,"charged_decode_ms":0,
        "full_preview_written":False,"automatic_promotion":False,"human_accuracy_verified":False}
    _write(output/"FROZEN_REGION_PLAN.json",report)
    try:
        if not regions:report["status"]="NO_CONFIRMED_TRIGGER"
        elif (len(regions)>max_regions or any(not p.full_coverage for p in plans)
              or sum(counts)>policy.max_jobs or sum(costs)>policy.max_decode_ms):
            report["status"]="DEFERRED_INCOMPLETE_GLOBAL_PLAN"
        else:
            replacements=[]
            for i,p in enumerate(plans):
                # Reserve future parents, not an optimistic average retry count.
                jobs=policy.max_jobs-report["charged_jobs"]-sum(counts[i+1:])
                ms=policy.max_decode_ms-report["charged_decode_ms"]-sum(costs[i+1:])
                wall=int(deadline-time.perf_counter())
                if wall<1:raise TimeoutError("Global wall budget exhausted")
                local=replace(policy,max_jobs=jobs,max_decode_ms=ms,max_wall_s=wall)
                target=output/f"region_{i+1:03d}"
                child=run_hierarchy(workspace=workspace,adapter=adapter,source=source,baseline=baseline,output=target,
                    windows=p.windows,required_span=(p.candidate_start_ms,p.candidate_end_ms),profile=profile,
                    model_name=model_name,vad_name=vad_name,expected_source_sha256=expected_source_sha256,
                    expected_baseline_sha256=expected_baseline_sha256,runtime_hashes=runtime_hashes,
                    policy=local,region_only=True)
                report["charged_jobs"]+=child["charged_jobs"];report["charged_decode_ms"]+=child["charged_decode_ms"]
                report["regions"].append({"region":i+1,"status":child["status"],"ledger_sha256":sha256_file(target/"hierarchy_decision_ledger.json"),
                    "charged_jobs":child["charged_jobs"],"charged_decode_ms":child["charged_decode_ms"]})
                if child["status"]!="REGION_PROVISIONAL_REVIEW_REQUIRED":raise ValueError("Region unresolved")
                preview=(target/"provisional_region.srt").read_text(encoding="utf-8")
                if _sha(preview)!=child["region_preview_sha256"]:raise ValueError("Region preview hash mismatch")
                replacements.append(RecoveryReplacement(i+1,(p.padded_start_ms,p.padded_end_ms),preview))
            full,ledger=assemble_multi_timeline(base,tuple(replacements),original_duration_ms=duration)
            if detect_pathologies(full,duration,policy=policy.detection):raise ValueError("Joint residual pathology")
            energy=energy_review(source,base,full,duration,tuple(x.window_ms for x in replacements),
                CandidateReviewPolicy(),deadline=deadline)
            if sha256_file(source)!=expected_source_sha256 or sha256_file(baseline)!=expected_baseline_sha256:
                raise ValueError("Source changed during recovery")
            if time.perf_counter()>deadline:raise TimeoutError("Global wall deadline")
            _write(output/"full_timeline_ledger.json",ledger)
            _text(output/"provisional_full_timeline.srt",full)
            report.update(status="COMPLETE_PROVISIONAL_REVIEW_REQUIRED",full_preview_written=True,
                          preview_sha256=_sha(full),hazards=ledger["hazards_count"],energy=energy)
    except (ValueError,TypeError,KeyError,OSError) as exc:
        report.update(status="UNRESOLVED_FAIL_CLOSED",failure_type=type(exc).__name__,
                      failure_reason=str(exc) if isinstance(exc,(ValueError,TimeoutError)) else type(exc).__name__)
    report["wall_s"]=round(time.perf_counter()-begin,3)
    _write(output/"hierarchical_regions_ledger.json",report)
    return report

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimental",action="store_true",required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True,help="Frozen run specification with explicit source/runtime SHA-256 values")
    args=parser.parse_args(argv)
    ws=args.workspace.resolve(strict=True)
    m=json.loads(ensure_inside(args.manifest,ws).read_text(encoding="utf-8-sig"))
    profile=DecodeProfile(**m["profile"])
    policy_fields=dict(m["policy"])
    from .controller import DetectionPolicy
    if "detection" in policy_fields:policy_fields["detection"]=DetectionPolicy(**policy_fields["detection"])
    if "child_escalations" in policy_fields:policy_fields["child_escalations"]=tuple(tuple(x) for x in policy_fields["child_escalations"])
    policy=HierarchyPolicy(**policy_fields)
    result=run_hierarchical_regions(workspace=ws,adapter=WhisperCppAdapter(ws,Engine(m["engine"])),
        source=ws/m["source"],baseline=ws/m["baseline"],output=ws/m["output"],profile=profile,
        model_name=m["model_name"],vad_name=m["vad_name"],expected_source_sha256=m["source_sha256"],
        expected_baseline_sha256=m["baseline_sha256"],runtime_hashes=m["runtime_hashes"],policy=policy,
        **m.get("planning",{}))
    print(json.dumps({k:result[k] for k in ("status","charged_jobs","charged_decode_ms","full_preview_written","wall_s")}))
    return 0 if result["status"] in ("COMPLETE_PROVISIONAL_REVIEW_REQUIRED","NO_CONFIRMED_TRIGGER") else 2

if __name__=="__main__":raise SystemExit(main())

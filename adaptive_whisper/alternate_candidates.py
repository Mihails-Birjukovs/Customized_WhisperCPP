"""Bounded alternate-language decodes; never replace the selected candidate."""
from dataclasses import replace
from pathlib import Path
import json,time
from .backend import DecodeProfile,sha256_file

def execute_candidates(*,chosen,work,runner,model_name,vad_name,policy,report,started):
    review=policy.candidate_review
    proposals=chosen["language_review"]["retry_proposals"]
    if not review.execute_language_retries:
        return {"status":"DISABLED","rows":[],"automatic_promotion":False}
    rows=[]
    used=0
    for proposal in proposals:
        job=proposal["job"]
        row={"job":job,"language":proposal["language"],"status":"NOT_RUN","automatic_promotion":False}
        rows.append(row)
        window=next(x for x in chosen["windows"] if x["job"]==job)
        start,end=proposal["source_interval_ms"];span=end-start
        remaining=int(policy.max_wall_s-(time.perf_counter()-started))
        if (used>=review.max_language_retry_jobs or
            report["native_jobs_executed"]>=policy.max_total_jobs or
            report["total_transcribed_audio_ms"]+span>policy.max_total_decode_ms or remaining<1):
            row["status"]="DEFERRED_SHARED_BUDGET";continue
        original=work/"jobs"/f"w{job:03d}"; audio=work/"audio"/f"w{job:03d}.wav"
        target=work/"language_alternates"/f"w{job:03d}_{proposal['language']}"
        try:
            if (start,end)!=(window["source_start_ms"],window["source_end_ms"]) or span<=0:
                raise ValueError("Source scope mismatch")
            if proposal["language"]!=review.expected_language or proposal["basis"]!="explicit_expected_language":
                raise ValueError("No explicitly authorized language")
            original_record=json.loads((original/"result.json").read_text(encoding="utf-8-sig"))
            hashes=original_record["hashes"]
            if set(hashes)!={"model","vad","audio","binary"} or hashes["audio"]!=sha256_file(audio) or hashes["audio"]!=window["source_window_sha256"]:
                raise ValueError("Original input hash mismatch")
            profile=DecodeProfile(**chosen["effective_profile"])
            if profile.language!="auto" or original_record["profile"]!=chosen["effective_profile"]:
                raise ValueError("Original decoding profile mismatch")
            if original_record["exit_code"]!=0 or not original_record["inference_passed"]:
                raise ValueError("Original native receipt incomplete")
            if not callable(getattr(runner,"input_hashes",None)):
                raise ValueError("Adapter lacks qualified hash preflight")
            if runner.input_hashes(audio,model_name,vad_name)!=hashes:
                raise ValueError("Runtime hash mismatch")
            if target.exists():raise FileExistsError("Alternate target exists")
            target.parent.mkdir(exist_ok=True)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            row.update(status="BLOCKED_PREFLIGHT",reason_type=type(exc).__name__);continue
        # The input hashing step also consumes wall time. Recheck before launch.
        remaining=int(policy.max_wall_s-(time.perf_counter()-started))
        if remaining<1:
            row["status"]="DEFERRED_SHARED_BUDGET";continue
        timeout=min(remaining,review.language_retry_timeout_s)
        used+=1
        report["native_jobs_executed"]+=1
        report["total_transcribed_audio_ms"]+=span
        row.update(charged_decode_ms=span,timeout_s=timeout,original_receipt_sha256=sha256_file(original/"result.json"))
        kwargs={"timeout_s":timeout,"expected_hashes":hashes}
        if policy.watchdog is not None:kwargs["watchdog"]=policy.watchdog
        try:
            record=runner.run_once(audio,model_name,vad_name,target,replace(profile,language=proposal["language"]),**kwargs)
            from .controller import _safe_native_json_artifact,detect_pathologies
            srt=target/"transcript.srt"
            integrity=_safe_native_json_artifact(target,record)
            from .diagnostics import parse_srt
            content=srt.read_text(encoding="utf-8-sig",errors="strict")
            cues=parse_srt(content)
            anomalies=detect_pathologies(content,span,policy=policy.detection)
            valid=(record.get("hashes")==hashes and type(record.get("exit_code")) is int
                   and record["exit_code"]==0 and record.get("inference_passed") is True
                   and record.get("timed_out") is False
                   and integrity["status"] in ("strict_native_valid","reversible_token_fragment_derived")
                   and bool(cues) and not anomalies)
            row.update(status="SEPARATE_REVIEW_CANDIDATE" if valid else "ALTERNATE_REJECTED_OR_REVIEW_REQUIRED",
                       json_quality=integrity,native_exit_code=record.get("exit_code"),
                       output_sha256=sha256_file(srt),native_receipt_sha256=sha256_file(target/"result.json"),
                       relative_dir=target.relative_to(work).as_posix(),cue_count=len(cues),
                       output_anomalies=[x.kind for x in anomalies])
        except (ValueError,KeyError,TypeError,OSError) as exc:
            row.update(status="ALTERNATE_EXECUTION_INCOMPLETE",reason_type=type(exc).__name__)
    return {"status":"BOUNDED_ALTERNATES_EVALUATED","rows":rows,
            "charged_jobs":used,"automatic_promotion":False,"selected_attempt_unchanged":True}

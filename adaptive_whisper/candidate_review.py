"""Opt-in candidate review: diagnostic evidence, not speech truth or auto-release."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import re
from .coverage import CoveragePolicy, energy_masks_many, region_energy_from_mask

_LANG = re.compile(r"[a-z]{2,3}(?:-[a-z]{2,8})?\Z")
_NATIVE = re.compile(r"auto-detected language:\s*([a-z][a-z-]*)\s*\(p\s*=\s*([0-9.]+)\)", re.I)

@dataclass(frozen=True)
class CandidateReviewPolicy:
    expected_language: str | None = None  # Explicit caller assertion, not inferred truth.
    low_probability: float = .50
    neighbor_probability: float = .80
    energy_thresholds: tuple[float, ...] = (-48., -42., -36.)
    energy_worsening_ms: int = 1000
    energy_min_agreement: int = 2
    energy_review: bool = True
    max_energy_source_ms: int = 14400000  # Four-hour explicit source cap; not a speech criterion.
    boundary_guard_ms: int = 1500
    execute_language_retries: bool = False
    max_language_retry_jobs: int = 1
    language_retry_timeout_s: int = 240

    def __post_init__(self):
        if self.max_language_retry_jobs<1 or self.language_retry_timeout_s<1:
            raise ValueError('Invalid alternate budget')
        if self.execute_language_retries and self.expected_language is None:
            raise ValueError('Alternate execution requires explicit expected language')
        if self.expected_language is not None and not _LANG.fullmatch(self.expected_language):
            raise ValueError("Expected language must be an explicit code")
        if not (0 < self.low_probability < self.neighbor_probability <= 1):
            raise ValueError("Invalid language thresholds")
        if (len(set(self.energy_thresholds)) != len(self.energy_thresholds)
                or not all(-90 <= t <= 0 for t in self.energy_thresholds)
                or not 1 <= self.energy_min_agreement <= len(self.energy_thresholds)
                or self.energy_worsening_ms < 1 or self.max_energy_source_ms < 100
                or self.boundary_guard_ms < 100):
            raise ValueError("Invalid energy review thresholds")

def language_evidence(log: str, configured: str) -> dict:
    if configured != "auto":
        return {"language": configured, "probability": None,
                "kind": "explicit_constraint_not_detection"}
    matches = _NATIVE.findall(log)
    if len(matches) != 1:
        return {"language": None, "probability": None, "kind": "missing_or_ambiguous"}
    lang, value = matches[0]
    try:
        p = float(value)
    except ValueError:
        p = float("nan")
    if not _LANG.fullmatch(lang.lower()) or not math.isfinite(p) or not 0 <= p <= 1:
        return {"language": None, "probability": None, "kind": "invalid"}
    return {"language": lang.lower(), "probability": p, "kind": "native_auto_detection"}

def language_review(windows: list[dict], policy: CandidateReviewPolicy) -> dict:
    findings = []
    proposals = []
    for i, row in enumerate(windows):
        job = row["job"]
        e = row["language_evidence"]
        lang, p = e["language"], e["probability"]
        low = e["kind"] == "native_auto_detection" and p < policy.low_probability
        conflict = bool(policy.expected_language and lang and lang != policy.expected_language)
        if low:
            findings.append({"code": "LOW_LANGUAGE_CONFIDENCE", "job": job})
        if conflict:
            findings.append({"code": "EXPECTED_LANGUAGE_CONFLICT", "job": job})
        if e["kind"] in ("missing_or_ambiguous", "invalid"):
            findings.append({"code": "LANGUAGE_EVIDENCE_UNAVAILABLE", "job": job})
        if i and lang and windows[i-1]["language_evidence"]["language"] not in (None,lang):
            previous=windows[i-1]["language_evidence"]
            findings.append({"code": "ADJACENT_LANGUAGE_CHANGE_REVIEW", "jobs": [windows[i-1]["job"],job],
                             "both_high_confidence":all(x["kind"]=="native_auto_detection" and x["probability"]>=policy.neighbor_probability for x in (previous,e)),
                             "code_switching_possible":True})
        if policy.expected_language and (low or conflict) and e["kind"] == "native_auto_detection":
            proposals.append({"job":job,"source_interval_ms":[row["source_start_ms"],row["source_end_ms"]],
                              "language":policy.expected_language,"basis":"explicit_expected_language",
                              "disposition":"SEPARATE_BOUNDED_CANDIDATE_ONLY"})
    return {"findings":findings,"retry_proposals":proposals,
            "no_automatic_language_forcing":True,"no_automatic_promotion":True,
            "probabilities_not_calibrated":True,"code_switching_not_ruled_out":True}

def energy_review(audio: Path, baseline: str, candidate: str, duration: int,
                  scopes: tuple[tuple[int,int], ...], policy: CandidateReviewPolicy, *, deadline:float|None=None) -> dict:
    if not policy.energy_review:
        return {"status":"DISABLED","flags":[]}
    if duration > policy.max_energy_source_ms:
        return {"status":"DEFERRED_SOURCE_DURATION_LIMIT","flags":["ENERGY_REVIEW_NOT_COMPLETED"]}
    regions = {"full_source": (0,duration)}
    for i,(start,end) in enumerate(scopes,1):
        if not 0 <= start < end <= duration:
            raise ValueError("Invalid source clock")
        regions[f"region_{i}"] = (start,end)
        for label,b in (("start",start),("end",end)):
            if 0 < b < duration:
                regions[f"region_{i}_{label}"]=(max(0,b-policy.boundary_guard_ms),min(duration,b+policy.boundary_guard_ms))
    policies=tuple(CoveragePolicy(energy_dbfs=t) for t in policy.energy_thresholds)
    masks,actual_duration=energy_masks_many(audio,policies,deadline=deadline)
    if actual_duration!=duration:raise ValueError('Energy/source clock mismatch')
    measurements = {}
    flags = []
    for label,(s,e) in regions.items():
        # Require at least one complete 100-ms energy bin.
        if (s+99)//100 >= e//100:
            flags.append("ENERGY_REVIEW_INSUFFICIENT_INTERVAL_"+label.upper())
            continue
        vals=[]
        import time
        if deadline is not None and time.perf_counter()>=deadline:
            raise TimeoutError("Energy review budget exhausted")
        for mask,p in zip(masks,policies):
            a=region_energy_from_mask(mask,duration,baseline,s,e,p)
            b=region_energy_from_mask(mask,duration,candidate,s,e,p)
            vals.append({"threshold_dbfs":p.energy_dbfs,"baseline":a,"candidate":b,
                         "delta_uncovered_energy_ms":b["uncaptioned_high_energy_ms"]-a["uncaptioned_high_energy_ms"]})
        measurements[label]=vals
        if sum(x["delta_uncovered_energy_ms"]>=policy.energy_worsening_ms for x in vals)>=policy.energy_min_agreement:
            flags.append("ENERGY_COVERAGE_WORSENING_"+label.upper())
    return {"status":"EXPLORATORY_MEASURED","flags":flags,"measurements":measurements,
            "not_speech_truth":True,"looping_baseline_can_inflate_coverage":True}

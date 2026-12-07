"""Review-only whole-cue ownership alternatives on the original source clock."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import time
from .diagnostics import parse_srt
from .full_timeline import assemble_full_timeline
from .coverage import CoveragePolicy,energy_masks_many,region_energy_from_mask
from .controller import detect_pathologies

@dataclass(frozen=True)
class BoundarySearchPolicy:
    shifts_ms: tuple[int,...]=(0,500,1000,1500)
    guard_ms: int=3000
    thresholds_dbfs: tuple[float,...]=(-48.,-42.,-36.)
    max_variants: int=16

    def __post_init__(self):
        if (not self.shifts_ms or self.shifts_ms[0]!=0
            or tuple(sorted(set(self.shifts_ms)))!=self.shifts_ms
            or any(type(x) is not int or x<0 or x>self.guard_ms for x in self.shifts_ms)
            or self.guard_ms<100 or self.max_variants<1
            or len(self.shifts_ms)**2>self.max_variants
            or not self.thresholds_dbfs):
            raise ValueError("Invalid bounded boundary search policy")

def _identity(p):
    return (p["source"],p["source_cue_index"],p["start_ms"],p["end_ms"],p["source_text_sha256"])

def _hazards(ledger):
    return Counter(h["code"] for h in ledger["hazards"])

def _triggers(srt,duration):
    return Counter((x.kind,x.start_ms,x.end_ms,x.signal) for x in detect_pathologies(srt,duration))

def _contained(delta,guards):
    return all(any(a<=x[2]<x[3]<=b for a,b in guards) for x in delta)

def propose_boundary_alternatives(baseline:str,recovery:str,*,audio:Path,
        duration_ms:int,decoded_scope_ms:tuple[int,int],
        policy:BoundarySearchPolicy=BoundarySearchPolicy(),deadline:float|None=None):
    """Return original preview, separate candidate previews and text-free ledger.

    Ownership may shrink but never extend beyond actual decoded support.
    Retain exact original cue identities/times, reject changes outside fixed
    guard bands, new hazard types/counts, new detector triggers, or increased
    uncovered energy. No acoustic word assignment or release authorization.
    """
    s,e=decoded_scope_ms
    original,ledger=assemble_full_timeline(baseline,recovery,
        original_duration_ms=duration_ms,repaired_audio_window_ms=(s,e))
    guards=tuple((max(0,x-policy.guard_ms),min(duration_ms,x+policy.guard_ms))
                 for x in (s,e) if 0<x<duration_ms)
    old=Counter(_identity(p) for p in ledger["cue_source_provenance"])
    old_h=_hazards(ledger);old_t=_triggers(original,duration_ms)
    rows=[];previews={}
    result={"schema":"whispercpp/bounded-ownership-alternatives/v1",
        "decoded_scope_ms":[s,e],"fixed_guard_bands_ms":guards,
        "original_sha256":ledger["output_srt_sha256"],"original_hazards":dict(old_h),
        "original_detector_triggers":sum(old_t.values()),"automatic_promotion":False,
        "source_word_timing_inferred":False,"candidates":rows}
    if not guards or not old_h:
        result["status"]="NO_INTERIOR_HAZARDOUS_BOUNDARY";return original,previews,result
    ps=tuple(CoveragePolicy(energy_dbfs=x) for x in policy.thresholds_dbfs)
    masks,n=energy_masks_many(audio,ps,deadline=deadline)
    if n!=duration_ms:raise ValueError("Audio/source clock mismatch")
    rois=((0,n),)+guards
    def energy(text):
        return [region_energy_from_mask(mask,n,text,a,b,p)["uncaptioned_high_energy_ms"]
                for a,b in rois if (a+99)//100<b//100
                for mask,p in zip(masks,ps)]
    old_energy=energy(original)
    seen={ledger["output_srt_sha256"]}
    for ds in (policy.shifts_ms if s>0 else (0,)):
        for de in (policy.shifts_ms if e<duration_ms else (0,)):
            if not (ds or de):continue
            if deadline is not None and time.perf_counter()>=deadline:
                raise TimeoutError("Boundary search deadline exhausted")
            a,b=s+ds,e-de
            row={"ownership_ms":[a,b],"status":"REJECTED","reasons":[]}
            rows.append(row)
            if a>=b:
                row["reasons"].append("EMPTY_OWNERSHIP");continue
            try:
                text,rep=assemble_full_timeline(baseline,recovery,original_duration_ms=n,
                     repaired_audio_window_ms=(a,b))
            except ValueError:
                row["reasons"].append("ASSEMBLY_INVALID");continue
            h=_hazards(rep);t=_triggers(text,n)
            new=Counter(_identity(p) for p in rep["cue_source_provenance"])
            delta=list((old-new).elements())+list((new-old).elements())
            row.update(hazards=dict(h),detector_triggers=sum(t.values()),changed_cue_count=len(delta),
                       output_sha256=rep["output_srt_sha256"])
            if not delta:row["reasons"].append("NO_CUE_CHANGE")
            if not _contained(delta,guards):row["reasons"].append("CHANGE_OUTSIDE_FIXED_GUARD")
            if h-old:row["reasons"].append("NEW_OR_INCREASED_HAZARD")
            if sum(h.values())>=sum(old_h.values()):row["reasons"].append("NO_HAZARD_REDUCTION")
            if t-old_t:row["reasons"].append("NEW_DETECTOR_TRIGGER")
            if row["reasons"]:continue
            delta_energy=[x-y for x,y in zip(energy(text),old_energy)]
            row["uncovered_energy_delta_ms"]=delta_energy
            if any(x>0 for x in delta_energy):
                row["reasons"].append("INCREASED_UNCOVERED_ENERGY");continue
            if row["output_sha256"] in seen:
                row["reasons"].append("DUPLICATE_OUTPUT");continue
            seen.add(row["output_sha256"])
            row["status"]="SEPARATE_STRUCTURAL_REVIEW_CANDIDATE"
            previews[row["output_sha256"]]=(text,rep)
    result["status"]="REVIEW_CANDIDATES_AVAILABLE" if previews else "NO_QUALIFYING_ALTERNATIVE"
    result["candidate_count"]=len(previews)
    result["energy_proxy_not_speech_truth"]=True
    result["inherited_native_join_conflicts_not_resolved_by_this_search"]=True
    return original,previews,result

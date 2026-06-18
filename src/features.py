"""
Feature extraction from nested candidate profiles.

This is where the anti-keyword-stuffing intelligence lives. Instead of trusting
the self-listed skills array, we read what the candidate actually DID:

  - Classify every role in career_history (ML / SWE / non-technical).
  - Measure applied-ML years from real tenure, not claims.
  - Scan career descriptions for evidence of building retrieval/ranking/
    search/recommendation/ML systems (the JD's true target).
  - Compute per-skill TRUST from proficiency x duration x endorsements x
    verified assessment scores, so stuffed keywords contribute little.
  - Derive behavioral availability and internal-consistency (honeypot) signals.

Every feature is cheap to compute so the full 100k pool processes in well under
the 5-minute CPU budget.
"""
from __future__ import annotations

import datetime
import math
import re
from typing import Dict, List

try:
    from . import config
except ImportError:
    import config


_WS = re.compile(r"\s+")
_REF_DATE = datetime.date.fromisoformat(config.REFERENCE_DATE)


def _clean(text) -> str:
    if not text:
        return ""
    return _WS.sub(" ", str(text).lower()).strip()


def _any_in(text: str, patterns) -> bool:
    return any(p in text for p in patterns)


def _count_in(text: str, patterns) -> int:
    return sum(text.count(p) for p in patterns)


def _parse_date(s):
    if not s:
        return None
    try:
        return datetime.date.fromisoformat(s)
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------------
# Role classification
# --------------------------------------------------------------------------
def _classify_title(title: str) -> str:
    t = _clean(title)
    if _any_in(t, config.ML_TITLE_PATTERNS):
        return "ml"
    if _any_in(t, config.SWE_TITLE_PATTERNS):
        return "swe"
    if _any_in(t, config.NONTECH_TITLE_PATTERNS):
        return "nontech"
    return "other"


# --------------------------------------------------------------------------
# Skill trust
# --------------------------------------------------------------------------
def _skill_trust(skill: dict, assessment_scores: dict) -> float:
    """Trust in a self-listed skill, in [0,1]. Stuffed keywords (no usage,
    no endorsements, no assessment) score low even at 'expert' proficiency."""
    prof = config.PROFICIENCY_FACTOR.get(str(skill.get("proficiency", "")).lower(), 0.5)
    dur = skill.get("duration_months", 0) or 0
    dur_factor = min(dur / 24.0, 1.0)            # 2+ yrs of use -> full
    end = skill.get("endorsements", 0) or 0
    end_factor = min(math.log1p(end) / math.log1p(30), 1.0)

    trust = 0.40 * prof + 0.40 * dur_factor + 0.20 * end_factor
    # Hard discount for "mastery with zero usage" — a classic stuffing/honeypot tell.
    if dur == 0 and prof >= 0.90:
        trust *= 0.30
    # Verified Redrob assessment for this skill is a strong trust boost.
    name = _clean(skill.get("name"))
    for assessed, score in assessment_scores.items():
        if _clean(assessed) == name:
            trust = min(1.0, trust + 0.25 * (score / 100.0))
            break
    return max(0.0, min(1.0, trust))


def _skill_group_scores(skills: List[dict], assessment_scores: dict) -> Dict[str, float]:
    """Trust-weighted coverage per JD skill group, each normalized to [0,1]."""
    # Pre-compute trust per skill name.
    trusted = []
    for s in skills:
        name = _clean(s.get("name"))
        if not name:
            continue
        trusted.append((name, _skill_trust(s, assessment_scores)))

    group_scores = {}
    for group, spec in config.SKILL_GROUPS.items():
        target = spec["skills"]
        # Best trusted match per target skill, summed and normalized by group size.
        hit = 0.0
        for tgt in target:
            best = 0.0
            for name, trust in trusted:
                if tgt == name or tgt in name or name in tgt:
                    best = max(best, trust)
            hit += best
        group_scores[group] = hit / len(target)
    return group_scores


# --------------------------------------------------------------------------
# Behavioral availability
# --------------------------------------------------------------------------
def _behavior_features(sig: dict) -> dict:
    def num(key, default=0.0):
        v = sig.get(key, default)
        return default if v is None else v

    last_active = _parse_date(sig.get("last_active_date"))
    days_inactive = (_REF_DATE - last_active).days if last_active else 365
    return {
        "recruiter_response_rate": float(num("recruiter_response_rate")),
        "interview_completion_rate": float(num("interview_completion_rate")),
        "profile_completeness": float(num("profile_completeness_score")) / 100.0,
        "open_to_work": 1.0 if sig.get("open_to_work_flag") else 0.0,
        "days_inactive": float(days_inactive),
        "saved_by_recruiters": float(num("saved_by_recruiters_30d")),
        "verified": (1.0 if sig.get("verified_email") else 0.0)
                    + (1.0 if sig.get("verified_phone") else 0.0)
                    + (1.0 if sig.get("linkedin_connected") else 0.0),
        "github_activity": float(num("github_activity_score", -1.0)),
    }


# --------------------------------------------------------------------------
# Internal consistency / honeypot signals
# --------------------------------------------------------------------------
def _consistency(profile: dict, career: List[dict], skills: List[dict],
                 education: List[dict]) -> dict:
    yoe = float(profile.get("years_of_experience", 0) or 0)
    total_months = sum((j.get("duration_months", 0) or 0) for j in career)
    career_years = total_months / 12.0
    max_tenure_years = max((j.get("duration_months", 0) or 0 for j in career),
                           default=0) / 12.0

    date_bad = 0
    earliest = None
    future = 0
    for j in career:
        sd, ed = _parse_date(j.get("start_date")), _parse_date(j.get("end_date"))
        dm = j.get("duration_months", 0) or 0
        if sd:
            earliest = sd if earliest is None or sd < earliest else earliest
            if sd > _REF_DATE:
                future += 1
        if sd and ed:
            if ed < sd:
                date_bad += 1
            months = (ed.year - sd.year) * 12 + (ed.month - sd.month)
            if abs(months - dm) > 9:
                date_bad += 1

    expert_zero = sum(1 for s in skills
                      if str(s.get("proficiency", "")).lower() in ("expert", "advanced")
                      and (s.get("duration_months", 0) or 0) == 0)

    edu_bad = 0
    for e in education:
        ey = e.get("end_year")
        if ey and earliest and earliest.year < ey - 1:
            edu_bad += 1

    return {
        "career_excess": career_years - yoe,         # jobs sum >> stated experience
        "single_job_excess": max_tenure_years - yoe,  # one job longer than career
        "date_bad": date_bad,
        "future_jobs": future,
        "expert_zero": expert_zero,
        "edu_bad": edu_bad,
    }


def honeypot_score(cons: dict) -> float:
    """0 = consistent, 1 = clearly impossible. Combines independent tells."""
    flags = 0.0
    if cons["career_excess"] > 3.0:
        flags += 1.0
    if cons["single_job_excess"] > 1.0:
        flags += 1.0
    if cons["date_bad"] >= 1:
        flags += 1.0
    if cons["future_jobs"] >= 1:
        flags += 1.0
    if cons["expert_zero"] >= 6:
        flags += 1.0
    # 2+ independent impossibilities -> treat as honeypot.
    return min(1.0, flags / 2.0)


# --------------------------------------------------------------------------
# Main extraction
# --------------------------------------------------------------------------
def extract(candidate: dict) -> dict:
    profile = candidate.get("profile", {}) or {}
    career = candidate.get("career_history", []) or []
    skills = candidate.get("skills", []) or []
    education = candidate.get("education", []) or []
    sig = candidate.get("redrob_signals", {}) or {}
    assessment_scores = sig.get("skill_assessment_scores", {}) or {}

    title = profile.get("current_title", "")
    current_class = _classify_title(title)

    # Per-role analysis.
    ml_months = swe_months = nontech_months = 0
    companies = []
    for j in career:
        cls = _classify_title(j.get("title", ""))
        dm = j.get("duration_months", 0) or 0
        if cls == "ml":
            ml_months += dm
        elif cls == "swe":
            swe_months += dm
        elif cls == "nontech":
            nontech_months += dm
        companies.append(_clean(j.get("company")))

    ml_years = ml_months / 12.0
    swe_years = swe_months / 12.0

    # System-building evidence from descriptions + summary + headline.
    career_text = " ".join(
        _clean(j.get("title", "")) + " " + _clean(j.get("description", ""))
        for j in career
    )
    blob = " ".join([
        _clean(profile.get("headline")),
        _clean(profile.get("summary")),
        career_text,
    ])
    strong_ev = _count_in(blob, config.SYSTEM_EVIDENCE_STRONG)
    weak_ev = _count_in(blob, config.SYSTEM_EVIDENCE_WEAK)

    group_scores = _skill_group_scores(skills, assessment_scores)
    off_target = _count_in(
        " ".join(_clean(s.get("name")) for s in skills), config.OFF_TARGET_SKILLS)

    consulting_only = (len(companies) > 0 and
                       all(_any_in(c, config.CONSULTING_FIRMS) for c in companies if c))

    location = _clean(profile.get("location")) + " " + _clean(profile.get("country"))
    in_preferred = _any_in(location, config.PREFERRED_CITIES)
    in_india = "india" in location
    willing_relocate = bool(sig.get("willing_to_relocate"))

    cons = _consistency(profile, career, skills, education)
    behavior = _behavior_features(sig)

    # Profile text for semantic matching (skills included but they are only
    # one of several semantic cues; weighting downstream keeps them honest).
    skill_names = ", ".join(_clean(s.get("name")) for s in skills)
    profile_text = " ".join([
        _clean(title), _clean(profile.get("headline")),
        _clean(profile.get("summary")), career_text,
        "skills: " + skill_names,
    ]).strip()

    return {
        "candidate_id": candidate.get("candidate_id", ""),
        "name": profile.get("anonymized_name", ""),
        "current_title": profile.get("current_title", ""),
        "country": profile.get("country", ""),
        "location": profile.get("location", ""),
        "years_experience": float(profile.get("years_of_experience", 0) or 0),
        "current_class": current_class,
        "ml_years": ml_years,
        "swe_years": swe_years,
        "nontech_months": nontech_months,
        "strong_evidence": strong_ev,
        "weak_evidence": weak_ev,
        "group_scores": group_scores,
        "off_target": off_target,
        "n_skills": len(skills),
        "consulting_only": consulting_only,
        "in_preferred_city": in_preferred,
        "in_india": in_india,
        "willing_relocate": willing_relocate,
        "consistency": cons,
        "honeypot": honeypot_score(cons),
        "behavior": behavior,
        "profile_text": profile_text,
        # carry a few raw fields for reasoning
        "recruiter_response_rate": behavior["recruiter_response_rate"],
        "days_inactive": behavior["days_inactive"],
    }

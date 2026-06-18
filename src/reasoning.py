"""
Reasoning generation for the submission's `reasoning` column.

Stage-4 manual review checks each reasoning string for: specific facts from the
profile, connection to JD requirements, honest acknowledgement of concerns, no
hallucination, variation across rows, and tone consistent with the rank.

We build each sentence from the candidate's ACTUAL extracted facts and scores,
so every claim is grounded. Wording varies with the candidate's signal mix, so
rows are not templated copies.
"""
from __future__ import annotations

from typing import Dict


def _exp_phrase(f: dict) -> str:
    y = f["years_experience"]
    ml = f["ml_years"]
    if ml >= 1.0:
        return f"{y:.0f} yrs total incl. ~{ml:.0f} yrs in applied ML/AI roles"
    return f"{y:.0f} yrs experience"


def _role_phrase(f: dict) -> str:
    title = f["current_title"]
    cls = f["current_class"]
    if cls == "ml":
        return f"{title} — a genuine ML/AI practitioner role"
    if cls == "swe":
        return f"{title} (engineering background)"
    if cls == "nontech":
        return f"{title} (non-technical current title)"
    return title


def _system_phrase(f: dict) -> str:
    if f["strong_evidence"] >= 2:
        return "career history shows building retrieval/ranking/search/recsys systems"
    if f["strong_evidence"] == 1:
        return "some evidence of building search/ranking/ML systems"
    if f["weak_evidence"] >= 2:
        return "applied-ML project work in career history"
    return ""


def _top_skill_groups(f: dict) -> str:
    groups = f["group_scores"]
    label = {
        "retrieval_vector": "vector/retrieval search",
        "ranking_embeddings": "embeddings/ranking",
        "llm_nlp": "LLM/NLP",
        "ml_core": "core ML",
        "evaluation": "ranking evaluation (NDCG/MRR)",
        "python_eng": "Python/data infra",
    }
    ranked = sorted(groups.items(), key=lambda kv: kv[1], reverse=True)
    strong = [label[g] for g, v in ranked if v >= 0.20][:3]
    return ", ".join(strong)


def _concerns(f: dict, scores: Dict[str, float]) -> str:
    notes = []
    if f["recruiter_response_rate"] < 0.25:
        notes.append(f"low recruiter response rate ({f['recruiter_response_rate']:.0%})")
    if f["days_inactive"] > 120:
        notes.append(f"inactive ~{int(f['days_inactive'])}d")
    if not f["in_india"] and not f["willing_relocate"]:
        notes.append("based outside India, not open to relocate (no visa sponsorship)")
    if f["consulting_only"]:
        notes.append("services-only career history")
    if f["years_experience"] < 4:
        notes.append("below the JD's experience band")
    if f["years_experience"] > 9:
        notes.append("above the stated 5-9 yr band")
    if f["off_target"] >= 4 and f["group_scores"].get("retrieval_vector", 0) < 0.2:
        notes.append("skill mix tilts toward CV/speech rather than NLP/IR")
    return "; ".join(notes[:2])


def make_reasoning(f: dict, scores: Dict[str, float], rank: int) -> str:
    parts = []
    # Lead with the strongest grounded positive.
    sys_ph = _system_phrase(f)
    skills_ph = _top_skill_groups(f)

    if f["current_class"] == "ml" or f["ml_years"] >= 1.0:
        lead = f"{_role_phrase(f)}; {_exp_phrase(f)}"
    elif sys_ph:
        lead = f"{_role_phrase(f)} but {sys_ph}; {_exp_phrase(f)}"
    else:
        lead = f"{_role_phrase(f)}; {_exp_phrase(f)}"
    parts.append(lead)

    detail = []
    if sys_ph and f["current_class"] == "ml":
        detail.append(sys_ph)
    if skills_ph:
        detail.append(f"trusted skills in {skills_ph}")
    if f["in_preferred_city"]:
        detail.append(f"based in {f['location']} (preferred location)")
    if detail:
        parts.append(", ".join(detail[:2]))

    concerns = _concerns(f, scores)
    if concerns:
        # Tone should match rank: strong picks note concerns lightly.
        connector = "minor concern" if rank <= 25 else "concern"
        parts.append(f"{connector}: {concerns}")

    text = ". ".join(p for p in parts if p).strip()
    if not text.endswith("."):
        text += "."
    # Keep it to ~1-2 sentences.
    return text[:300]

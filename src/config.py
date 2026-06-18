"""
Configuration for the Redrob "Intelligent Candidate Discovery & Ranking" ranker.

All domain knowledge derived from the released Job Description (Senior AI
Engineer, Founding Team) and the dataset documentation lives here. The JD is
unusually explicit about what is wanted and what is a trap, so we encode that
intelligence directly:

  - Keyword-stuffed skill lists are a TRAP. The decisive signal is the
    candidate's actual CAREER (titles held + what they built), not their
    self-listed skills.
  - "Plain-language Tier-5s" who built ranking/search/recommendation systems
    at product companies are fits even without buzzwords.
  - Behavioral signals gate availability (an inactive, unresponsive
    perfect-on-paper candidate is not actually hireable).
  - ~80 honeypots have internally impossible profiles -> must be excluded.

Everything is tunable from this single file for auditability.
"""
from __future__ import annotations

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")

DEFAULT_CANDIDATES = os.path.join(DATA_DIR, "candidates.jsonl")
DEFAULT_JD = os.path.join(DATA_DIR, "job_description.md")
DEFAULT_OUTPUT = os.path.join(PROJECT_ROOT, "submission.csv")

TOP_N = 100
RANDOM_SEED = 42

# "Today" anchor for recency calculations (latest plausible activity in data).
REFERENCE_DATE = "2026-06-18"

# ---------------------------------------------------------------------------
# Final score composition. These blend the component scores (each in [0,1]).
# Role/career authenticity dominates because the JD says so explicitly.
# ---------------------------------------------------------------------------
SCORE_WEIGHTS = {
    "role": 0.42,        # career-based: are they actually an ML/IR practitioner?
    "skill": 0.18,       # trust-weighted JD skill coverage
    "system": 0.22,      # built ranking/retrieval/search/recsys systems (gated)
    "semantic": 0.10,    # TF-IDF/embedding similarity to JD (supporting only)
    "experience": 0.08,  # closeness to the 5-9 / 6-8 yr band + applied-ML years
}

# Behavioral availability is a MULTIPLIER on the relevance score, not an
# additive term (the signals doc frames it as a modifier).
BEHAVIOR_MULT_RANGE = (0.60, 1.10)

# ---------------------------------------------------------------------------
# Title taxonomy
# ---------------------------------------------------------------------------
# Genuine AI/ML/IR practitioner titles (strong positive).
ML_TITLE_PATTERNS = [
    "machine learning", "ml engineer", "ml scientist", "ai engineer",
    "applied scientist", "research engineer", "research scientist",
    "data scientist", "nlp engineer", "nlp scientist", "search engineer",
    "relevance engineer", "ranking engineer", "recommendation",
    "deep learning", "ai research", "mlops", "ml ops",
]
# Software engineering titles (neutral-positive; can host real ML system work).
SWE_TITLE_PATTERNS = [
    "software engineer", "backend engineer", "back end", "full stack",
    "fullstack", "developer", "data engineer", "analytics engineer",
    "platform engineer", "devops", "cloud engineer", "frontend",
]
# Clearly non-technical titles (strong negative for THIS role unless career
# history proves otherwise -> "plain-language Tier-5" rescue path).
NONTECH_TITLE_PATTERNS = [
    "marketing", "hr ", "human resresource", "human resource", "accountant",
    "sales", "operations manager", "customer support", "civil engineer",
    "mechanical engineer", "graphic designer", "content writer",
    "project manager", "business analyst", "recruiter", "hr manager",
    "operations", "qa engineer", "quality assurance",
]

# ---------------------------------------------------------------------------
# System-building evidence (from career descriptions / summary / headline).
# These are what the JD actually wants: shipped retrieval/ranking/search/
# recommendation/ML systems to real users.
# ---------------------------------------------------------------------------
SYSTEM_EVIDENCE_STRONG = [
    "recommendation system", "recommender system", "ranking system",
    "retrieval system", "search relevance", "search ranking",
    "semantic search", "vector search", "learning to rank", "learning-to-rank",
    "embedding", "rag ", "retrieval-augmented", "retrieval augmented",
    "personalization", "recsys", "information retrieval", "candidate ranking",
    "hybrid search", "reranking", "re-ranking", "relevance tuning",
    "matching engine", "fine-tune", "fine tuning", "fine-tuning",
]
SYSTEM_EVIDENCE_WEAK = [
    "machine learning model", "ml model", "ml pipeline", "model training",
    "trained a model", "deep learning", "nlp", "transformer", "deployed model",
    "inference", "feature engineering", "a/b test", "ab test", "ndcg", "mrr",
    "production model", "classifier", "neural network", "scikit",
]

# ---------------------------------------------------------------------------
# JD-relevant skill taxonomy with importance weights (used with TRUST weighting).
# ---------------------------------------------------------------------------
SKILL_GROUPS = {
    "retrieval_vector": {
        "weight": 3.0,
        "skills": ["faiss", "pinecone", "weaviate", "qdrant", "milvus",
                   "elasticsearch", "opensearch", "vector search",
                   "vector database", "semantic search", "information retrieval",
                   "bm25", "hybrid search", "reranking", "re-ranking"],
    },
    "ranking_embeddings": {
        "weight": 3.0,
        "skills": ["embeddings", "sentence-transformers", "sentence transformers",
                   "bge", "e5", "learning to rank", "learning-to-rank",
                   "ranking", "recommendation", "recommender",
                   "recommendation systems", "retrieval"],
    },
    "llm_nlp": {
        "weight": 2.5,
        "skills": ["llm", "large language models", "fine-tuning llms",
                   "fine-tuning", "lora", "qlora", "peft", "transformers",
                   "nlp", "prompt engineering", "rag", "hugging face",
                   "langchain", "llamaindex"],
    },
    "ml_core": {
        "weight": 2.0,
        "skills": ["machine learning", "deep learning", "pytorch", "tensorflow",
                   "scikit-learn", "mlops", "model deployment", "keras",
                   "xgboost", "lightgbm"],
    },
    "evaluation": {
        "weight": 2.0,
        "skills": ["ndcg", "mrr", "map", "a/b testing", "ab testing",
                   "evaluation", "offline evaluation", "experimentation"],
    },
    "python_eng": {
        "weight": 1.0,
        "skills": ["python", "fastapi", "flask", "spark", "airflow", "sql",
                   "kafka", "docker", "kubernetes", "aws", "gcp", "azure",
                   "snowflake", "databricks"],
    },
}

# Skills the JD explicitly says are NOT what they want when they dominate.
OFF_TARGET_SKILLS = [
    "image classification", "object detection", "computer vision", "opencv",
    "gans", "speech recognition", "tts", "asr", "robotics", "image segmentation",
    "photoshop", "tailwind", "react", "angular", "seo", "excel", "powerpoint",
    "accounting", "marketing", "content writing", "six sigma", "sap",
]

# Consulting-only career penalty (JD: "people who have only worked at
# consulting firms in their entire career ... not a fit").
CONSULTING_FIRMS = ["tcs", "tata consultancy", "infosys", "wipro", "accenture",
                    "cognizant", "capgemini", "hcl", "tech mahindra", "mindtree",
                    "ltimindtree", "deloitte", "mphasis"]

# Location preference (JD: Pune/Noida preferred; Hyderabad/Mumbai/Delhi NCR
# welcome; outside India case-by-case, no visa sponsorship).
PREFERRED_CITIES = ["pune", "noida", "hyderabad", "mumbai", "delhi", "gurgaon",
                    "gurugram", "bengaluru", "bangalore", "delhi ncr", "ncr"]

PROFICIENCY_FACTOR = {
    "beginner": 0.40, "intermediate": 0.70, "advanced": 0.90, "expert": 1.00,
}

# Experience band (JD: 5-9 stated, 6-8 ideal; 4-5 of which applied ML).
EXP_IDEAL_LOW = 6.0
EXP_IDEAL_HIGH = 8.0
EXP_MIN = 4.0
EXP_MAX_USEFUL = 14.0
ML_YEARS_IDEAL = 4.0

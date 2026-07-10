"""
jd_agent.py

Purpose
-------
Convert arbitrary recruiter job descriptions into structured hiring
requirements for TalentMatch AI, capturing deep structured intent,
competencies, disqualifiers, and behavioral signals without hardcoding.

Repository Location
-------------------
agents/jd_agent.py

Features
--------
- Job title and seniority level detection
- Required vs Preferred section splitting
- Dynamic competency and preference extraction
- Disqualifier detection (e.g., research-only, management-only)
- Robust Experience Fit Profiles (Exact ranges, minimums, ideal bands)
- Company target preference signaling (Product, Startup, etc.)
- Behavioral and Culture requirement mapping
- Dynamic Ranking Intent policy generation
- Realistic Multivariable Confidence Scoring
- Capability Flagging and Priority Modeling

Python Version
--------------
Python 3.11+
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

# ---------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# ---------------------------------------------------------------------
# Dataclasses & Output Schemas
# ---------------------------------------------------------------------

@dataclass
class JobRequirements:
    # Backward Compatible Fields
    job_title: str
    seniority_level: str
    required_skills: List[str]
    preferred_skills: List[str]  # Added for separation
    required_domains: List[str]
    minimum_experience: float
    maximum_experience: float
    keywords: List[str]

    # Upgraded Intent & Competency Layer
    required_competencies: List[str] = field(default_factory=list)
    preferred_competencies: List[str] = field(default_factory=list)
    disqualifiers: List[str] = field(default_factory=list)
    
    # Precise Experience Metrics
    minimum_years: float = 0.0
    maximum_years: float = 0.0
    ideal_years_low: float = 0.0
    ideal_years_high: float = 0.0
    
    # Preference & Alignment Signals
    preferred_company_types: List[str] = field(default_factory=list)
    behavioral_requirements: List[str] = field(default_factory=list)
    culture_signals: List[str] = field(default_factory=list)
    evaluation_priorities: List[str] = field(default_factory=list)
    ranking_intent: Dict[str, Any] = field(default_factory=dict)
    
    # Explicit Capability Flags
    requires_retrieval_systems: bool = False
    requires_ranking_systems: bool = False
    requires_recommendation_systems: bool = False
    requires_embeddings: bool = False
    requires_vector_search: bool = False
    requires_evaluation_frameworks: bool = False
    requires_production_ml: bool = False
    
    # Structured Experience Band
    experience_band: Dict[str, float] = field(default_factory=dict)
    
    # Ranking Priorities
    ranking_priorities: Dict[str, float] = field(default_factory=dict)


@dataclass
class JobAnalysisResult:
    job_requirements: JobRequirements
    confidence_score: float


# ---------------------------------------------------------------------
# Knowledge Mapping & Dictionaries
# ---------------------------------------------------------------------

TITLE_MAPPING = {
    "ai engineer": "AI Engineer",
    "senior ai engineer": "Senior AI Engineer",
    "backend engineer": "Backend Engineer",
    "devops engineer": "DevOps Engineer",
    "lead devops engineer": "Lead DevOps Engineer",
    "data engineer": "Data Engineer",
    "data scientist": "Data Scientist",
    "product manager": "Product Manager",
    "software engineer": "Software Engineer",
    "machine learning engineer": "ML Engineer",
}

SKILL_DISPLAY_MAP = {
    "python": "Python", "sql": "SQL", "spark": "Spark", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "transformers": "Transformers",
    "sentencetransformers": "SentenceTransformers", "embeddings": "Embeddings",
    "faiss": "FAISS", "milvus": "Milvus", "pinecone": "Pinecone", "qdrant": "Qdrant",
    "weaviate": "Weaviate", "elasticsearch": "Elasticsearch", "opensearch": "OpenSearch",
    "redis": "Redis", "kafka": "Kafka", "airflow": "Airflow", "docker": "Docker",
    "kubernetes": "Kubernetes", "aws": "AWS", "azure": "Azure", "gcp": "GCP",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
    "scikit-learn": "Scikit-Learn", "langchain": "LangChain", "llamaindex": "LlamaIndex",
    "fastapi": "FastAPI", "django": "Django", "postgresql": "PostgreSQL",
    "mongodb": "MongoDB", "java": "Java", "go": "Go", "c++": "C++",
    "react": "React", "node.js": "Node.js"
}

DOMAINS = [
    "AI/ML", "Data Infrastructure", "Cloud Architecture", "Search Systems", 
    "Web Development", "Mobile Development", "Product Management"
]

COMPETENCY_MAP = {
    "retrieval_systems": ["retrieval", "rag", "search infrastructure", "vector search", "hybrid search"],
    "ranking_systems": ["ranking", "ranker", "learning-to-rank", "candidate ranking", "re-ranking", "xgboost", "lightgbm"],
    "recommendation_systems": ["recommendation", "personalization", "matching", "collaborative filtering"],
    "production_ml": ["deployed ml models", "model serving", "inference systems", "ml pipelines", "feature stores", "online ml systems", "ranking systems in production", "recommendation systems in production", "model monitoring", "real-time inference"],
    "evaluation_frameworks": ["eval", "evaluation framework", "benchmarking", "llm-as-a-judge", "offline benchmark"],
    "llm_fine_tuning": ["fine tuning", "fine-tune", "sft", "lora", "peft", "instruction tuning"],
    "distributed_systems": ["distributed systems", "ray", "spark", "high-throughput", "low-latency"],
    "data_pipelines": ["data pipelines", "etl", "data warehouse", "streaming"],
    "embeddings": ["embedding", "embeddings", "sentence transformers", "bge", "e5"],
    "vector_search": ["vector search", "vector database", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch"]
}

COMPANY_TYPES_MAP = {
    "startup": ["startup", "early stage", "series a", "founding team", "fast-paced"],
    "product_company": ["product company", "b2b", "b2c", "saas", "software product", "consumer internet"],
    "marketplace": ["marketplace", "matching platform", "two-sided"],
    "recruiting_platform": ["recruiting", "talent intelligence", "hr tech", "ats"],
}

BEHAVIORAL_MAP = {
    "communication": ["communication", "defend choices", "stakeholder management"],
    "ownership": ["ownership", "own the", "end-to-end"],
    "fast_moving": ["fast-moving", "ships fast", "move fast", "scrappy"],
    "builder_mindset": ["builder mindset", "just code", "hands-on", "system builder"],
    "ambiguity_tolerance": ["ambiguity", "not well-scoped", "changes every"],
    "customer_obsession": ["customer obsession", "user-centric", "customer-facing"],
}

DISQUALIFIER_TRIGGERS = [
    (r"(not a fit|reject|disqualify|not suitable).*?(consulting|agency|services firm)", "consulting_only_background"),
    (r"(pure|only|strictly).*?(research|academic|phd)", "research_only_background"),
    (r"(no production experience|never deployed models|notebook-only work|academic-only ml work)", "no_production_ml"),
    (r"(manager|management).*?(without coding|no longer coding|hands-off)", "management_without_coding"),
    (r"(recent|only).*?(langchain|wrapper|prompt engineering)", "recent_llm_only_experience")
]

EVALUATION_MAP = {
    "ranking_metrics": ["ndcg", "mrr", "map"],
    "ab_testing": ["a/b test", "ab testing", "offline-to-online"],
    "precision": ["precision", "top candidate precision", "precision@k"],
}


# ---------------------------------------------------------------------
# JDAgent Class Implementation
# ---------------------------------------------------------------------

class JDAgent:
    """
    Semantic understanding agent designed to extract genuine hiring intent, 
    competencies, and disqualifiers from arbitrary job descriptions.
    """

    def analyze_job_description(self, jd_text: str) -> JobAnalysisResult:
        if not jd_text or not jd_text.strip():
            return JobAnalysisResult(job_requirements=self._get_empty_requirements(), confidence_score=0.0)

        jd_lower = jd_text.lower()
        req_text, pref_text = self._split_jd_text(jd_lower)

        # 1. Title & Seniority Parsing
        job_title = "Unknown Role"
        for key, value in TITLE_MAPPING.items():
            if key in jd_lower:
                job_title = value
                break
        
        seniority_level = self._extract_seniority(jd_lower)

        # 2. Experience Extraction
        min_y, max_y, ideal_low, ideal_high = self._extract_experience(jd_lower)
        experience_band = {
            "minimum": min_y,
            "maximum": max_y,
            "ideal_low": ideal_low,
            "ideal_high": ideal_high
        }

        # 3. Dynamic Competency & Skill Extraction based on Text Section
        required_competencies = self._extract_by_pattern(req_text, COMPETENCY_MAP)
        preferred_competencies = self._extract_by_pattern(pref_text, COMPETENCY_MAP)
        
        required_skills = self._extract_skills(req_text)
        pref_raw = self._extract_skills(pref_text)
        preferred_skills = [skill for skill in pref_raw if skill not in required_skills]
        
        required_domains = [d for d in DOMAINS if any(term in req_text for term in d.lower().split("/"))]

        # 4. Contextual Trait Extraction
        preferred_company_types = self._extract_by_pattern(jd_lower, COMPANY_TYPES_MAP)
        behavioral_requirements = self._extract_by_pattern(jd_lower, BEHAVIORAL_MAP)
        culture_signals = self._extract_by_pattern(jd_lower, BEHAVIORAL_MAP) # Aliased to behaviors generally
        evaluation_priorities = self._extract_by_pattern(jd_lower, EVALUATION_MAP)
        
        # 5. Extract Disqualifiers using Regex Patterns
        disqualifiers = self._extract_disqualifiers(jd_lower)

        # 6. Extract Search Keywords safely
        raw_keywords = re.findall(r"\b[a-zA-Z]{4,15}\b", jd_lower)
        unique_keywords = list(dict.fromkeys(raw_keywords))[:15]

        # 7. Generate Ranking Intent Dynamically
        ranking_intent = {
            "prefer_production_ml": "production_ml" in required_competencies or "production_ml" in preferred_competencies,
            "prefer_retrieval_experience": "retrieval_systems" in required_competencies,
            "prefer_product_background": "product_company" in preferred_company_types,
            "prefer_startup_experience": "startup" in preferred_company_types,
            "prefer_hands_on_builders": "builder_mindset" in behavioral_requirements,
            "penalize_research_only": "research_only_background" in disqualifiers,
            "penalize_management_track": "management_without_coding" in disqualifiers
        }

        # 8. Capability Flags
        all_req_competencies = set(required_competencies)
        requires_retrieval_systems = "retrieval_systems" in all_req_competencies
        requires_ranking_systems = "ranking_systems" in all_req_competencies
        requires_recommendation_systems = "recommendation_systems" in all_req_competencies
        requires_embeddings = "embeddings" in all_req_competencies or "Embeddings" in required_skills
        requires_vector_search = "vector_search" in all_req_competencies
        requires_evaluation_frameworks = "evaluation_frameworks" in all_req_competencies
        requires_production_ml = "production_ml" in all_req_competencies

        # 9. Ranking Priorities Generation
        ranking_priorities = self._generate_ranking_priorities(
            all_req_competencies, behavioral_requirements, min_y, max_y
        )

        # Assemble Output
        req_profile = JobRequirements(
            job_title=job_title,
            seniority_level=seniority_level,
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            required_domains=required_domains,
            minimum_experience=min_y,
            maximum_experience=max_y,
            keywords=unique_keywords,
            required_competencies=required_competencies,
            preferred_competencies=preferred_competencies,
            disqualifiers=disqualifiers,
            minimum_years=min_y,
            maximum_years=max_y,
            ideal_years_low=ideal_low,
            ideal_years_high=ideal_high,
            preferred_company_types=preferred_company_types,
            behavioral_requirements=behavioral_requirements,
            culture_signals=culture_signals,
            evaluation_priorities=evaluation_priorities,
            ranking_intent=ranking_intent,
            requires_retrieval_systems=requires_retrieval_systems,
            requires_ranking_systems=requires_ranking_systems,
            requires_recommendation_systems=requires_recommendation_systems,
            requires_embeddings=requires_embeddings,
            requires_vector_search=requires_vector_search,
            requires_evaluation_frameworks=requires_evaluation_frameworks,
            requires_production_ml=requires_production_ml,
            experience_band=experience_band,
            ranking_priorities=ranking_priorities
        )

        confidence_score = self._calculate_confidence(req_profile)

        return JobAnalysisResult(job_requirements=req_profile, confidence_score=confidence_score)

    def extract_requirements(self, jd_text: str) -> JobRequirements:
        return self.analyze_job_description(jd_text).job_requirements

    # ---------------------------------------------------------------------
    # Internal Helper Utilities
    # ---------------------------------------------------------------------

    def _split_jd_text(self, jd_lower: str) -> Tuple[str, str]:
        """Splits the JD into Required and Preferred sections based on common headers."""
        preferred_patterns = [
            r"preferred qualifications", r"additional qualifications", r"preferred skills",
            r"preferred", r"good to have", r"good-to-have", r"nice to have",
            r"desired", r"bonus points", r"bonus", r"plus", r"would be great",
            r"ideally", r"we'd like you to have"
        ]
        split_index = len(jd_lower)
        for pattern in preferred_patterns:
            match = re.search(r'\b' + pattern + r'\b', jd_lower)
            if match:
                split_index = min(split_index, match.start())
                
        return jd_lower[:split_index], jd_lower[split_index:]

    def _extract_skills(self, text: str) -> List[str]:
        extracted = []
        for kw, display in SKILL_DISPLAY_MAP.items():
            escaped = re.escape(kw)
            if kw in ['c++', 'node.js']:
                pattern = r'(?:\b|\s)' + escaped + r'(?:\b|\s|$)'
            else:
                pattern = r'\b' + escaped + r'\b'
                
            if re.search(pattern, text):
                extracted.append(display)
        # Deduplicate while preserving general order
        return list(dict.fromkeys(extracted))

    def _extract_seniority(self, jd_lower: str) -> str:
        if re.search(r"\b(principal|staff)\b", jd_lower): return "principal"
        if re.search(r"\b(lead|manager|head)\b", jd_lower): return "lead"
        if re.search(r"\b(senior|sr)\b", jd_lower): return "senior"
        if re.search(r"\b(junior|jr|entry)\b", jd_lower): return "junior"
        return "mid"

    def _extract_experience(self, jd_lower: str) -> Tuple[float, float, float, float]:
        """Extracts minimum, maximum, and ideal experience ranges."""
        # 1. Range: 5-9 years, 5 to 9 years
        range_match = re.search(r"(\d+)\s*(?:[-–]|to)\s*(\d+)\s*years?", jd_lower)
        if range_match:
            min_y = float(range_match.group(1))
            max_y = float(range_match.group(2))
            return min_y, max_y, min_y + 1.0, max_y - 1.0

        # 2. Minimum/Plus: 5+ years, minimum 5 years, at least 5 years
        plus_match = re.search(r"(?:minimum|at least)?\s*(\d+)\s*(?:\+|years?\s*or\s*more|years?\s*\+)", jd_lower)
        if not plus_match:
             plus_match = re.search(r"(?:minimum|at least)\s*(\d+)\s*years?", jd_lower)

        if plus_match:
            min_y = float(plus_match.group(1))
            return min_y, 0.0, min_y, min_y + 2.0

        # 3. Exact: 7 years experience
        exact_match = re.search(r"(\d+)\s*years?\s*experience", jd_lower)
        if exact_match:
            min_y = float(exact_match.group(1))
            return min_y, min_y, min_y, min_y

        return 0.0, 0.0, 0.0, 0.0

    def _extract_by_pattern(self, text_lower: str, mapping_dict: Dict[str, List[str]]) -> List[str]:
        extracted: Set[str] = set()
        for unified_label, sub_patterns in mapping_dict.items():
            for pattern in sub_patterns:
                if pattern in text_lower:
                    extracted.add(unified_label)
                    break
        return list(extracted)
        
    def _extract_disqualifiers(self, text_lower: str) -> List[str]:
        extracted = set()
        for regex_pattern, unified_label in DISQUALIFIER_TRIGGERS:
            if re.search(regex_pattern, text_lower):
                extracted.add(unified_label)
        return list(extracted)

    def _generate_ranking_priorities(self, req_competencies: Set[str], behaviors: List[str], min_y: float, max_y: float) -> Dict[str, float]:
        semantic_w = 0.20
        exp_w = 0.20
        behav_w = 0.20
        int_w = 0.20
        kw_w = 0.20
        
        core_ml_flags = {"retrieval_systems", "ranking_systems", "recommendation_systems", "production_ml"}
        if any(c in req_competencies for c in core_ml_flags):
            semantic_w += 0.15
            kw_w -= 0.05
            int_w -= 0.10
            
        if behaviors:
            behav_w += 0.10
            kw_w -= 0.05
            int_w -= 0.05
            
        if min_y > 0 and max_y > 0:
            exp_w += 0.10
            kw_w -= 0.05
            int_w -= 0.05
            
        total = semantic_w + exp_w + behav_w + int_w + kw_w
        priorities = {
            "semantic_alignment": round(semantic_w / total, 2),
            "experience_alignment": round(exp_w / total, 2),
            "behavioral_signals": round(behav_w / total, 2),
            "integrity_signals": round(int_w / total, 2),
            "keyword_overlap": round(kw_w / total, 2)
        }
        
        # Ensure perfect sum of 1.0
        diff = 1.0 - sum(priorities.values())
        priorities["semantic_alignment"] = round(priorities["semantic_alignment"] + diff, 2)
        return priorities

    def _calculate_confidence(self, req: JobRequirements) -> float:
        """Calculates a realistic coverage confidence based on extracted fields."""
        score = 0.0
        if req.job_title != "Unknown Role": score += 0.15
        if req.seniority_level != "mid": score += 0.05
        if req.minimum_experience > 0: score += 0.15
        if req.required_skills: score += 0.15
        if req.preferred_skills: score += 0.10
        if req.required_competencies: score += 0.15
        if req.preferred_competencies: score += 0.05
        if req.behavioral_requirements: score += 0.05
        if req.preferred_company_types: score += 0.05
        if req.evaluation_priorities: score += 0.05
        if req.disqualifiers: score += 0.05
        
        return round(min(0.98, score), 2)

    def _get_empty_requirements(self) -> JobRequirements:
        return JobRequirements(
            job_title="Unknown Role",
            seniority_level="mid",
            required_skills=[],
            preferred_skills=[],
            required_domains=[],
            minimum_experience=0.0,
            maximum_experience=0.0,
            keywords=[],
            ranking_intent={},
            experience_band={},
            ranking_priorities={}
        )

# ---------------------------------------------------------------------
# Test Cases & Execution Block
# ---------------------------------------------------------------------

if __name__ == "__main__":
    test_jds = {
        "AI Engineer": """
            Looking for a Senior AI Engineer to join our founding team. 
            Minimum 5 years of experience required.
            Must have deployed ML models and vector search in production.
            Required Skills: Python, SQL, FAISS, PyTorch, Embeddings. 
            We need builders with a startup mindset who are comfortable with ambiguity.
            Nice to have: Experience with LLM fine tuning, LangChain, and recommendation systems.
            We will not accept academic-only ML work.
        """,
        "DevOps": """
            Lead DevOps Engineer required. 
            7-10 years experience.
            You will own our deployment pipelines and scale our infrastructure.
            Requirements: AWS, Kubernetes, Terraform, Docker.
            Preferred: Experience at a SaaS product company.
            Must have excellent communication skills.
        """,
        "Product Manager": """
            Product Manager for our new marketplace platform. 
            3+ years experience. 
            Need someone who understands two-sided matching and user-centric design.
            Bonus points for SQL skills. Fast-paced environment!
        """,
        "Data Scientist": """
            Data Scientist. 
            At least 4 years experience building predictive models.
            Required: Python, Spark. 
            Strong grasp of A/B testing and evaluation metrics like NDCG.
            No management without coding — this is a hands-on IC role.
        """,
        "Generic SWE": """
            Software Engineer. 2 to 5 years experience.
            Java, C++, and basic Web Development.
        """
    }

    jd_agent = JDAgent()

    print("\n=== DYNAMIC JD EXTRACTION ENGINE ===\n")

    for role_name, jd_text in test_jds.items():
        result = jd_agent.analyze_job_description(jd_text)
        req = result.job_requirements

        print(f"--- {role_name} ---")
        print(f"Title            : {req.job_title} ({req.seniority_level})")
        print(f"Confidence       : {result.confidence_score}")
        print(f"Experience Band  : {req.experience_band}")
        print(f"Required Skills  : {req.required_skills}")
        print(f"Preferred Skills : {req.preferred_skills}")
        print(f"Req Competencies : {req.required_competencies}")
        print(f"Pref Competencies: {req.preferred_competencies}")
        print(f"Capability Flags : PROD_ML={req.requires_production_ml} | VECTOR={req.requires_vector_search} | EMBED={req.requires_embeddings}")
        print(f"Ranking Pris     : {req.ranking_priorities}")
        print(f"Disqualifiers    : {req.disqualifiers}\n")
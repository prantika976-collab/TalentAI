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
- Modular Semantic Extraction Pipeline (Section Parsing -> Entity Extraction -> Inference)
- Job title and seniority level detection
- Required vs Preferred section splitting
- Dynamic competency and preference extraction
- Disqualifier detection (e.g., research-only, management-only)
- Robust Experience Fit Profiles (Exact ranges, minimums, ideal bands, requirement types)
- Company target preference signaling (Scale-up, Fintech, Enterprise SaaS, etc.)
- Behavioral and Culture requirement mapping
- Dynamic Ranking Intent policy generation
- Evidence-based Multivariable Confidence Scoring
- Capability Flagging and Priority Modeling derived from extracted evidence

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
    preferred_skills: List[str]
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
    experience_band: Dict[str, Any] = field(default_factory=dict)
    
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
    "mongodb": "MongoDB", "java": "Java", "go": "Go", "c++": "C++", "c#": "C#",
    ".net": ".NET", "react": "React", "node.js": "Node.js"
}

COMPETENCY_MAP = {
    "retrieval_systems": ["retrieval", "rag", "search infrastructure", "vector search", "hybrid search"],
    "ranking_systems": ["ranking", "ranker", "learning-to-rank", "candidate ranking", "re-ranking", "xgboost", "lightgbm"],
    "recommendation_systems": ["recommendation", "personalization", "matching", "collaborative filtering"],
    "production_ml": ["deployed ml models", "model serving", "inference systems", "ml pipelines", "feature stores", "online ml systems", "ranking systems in production", "recommendation systems in production", "model monitoring", "real-time inference"],
    "evaluation_frameworks": ["eval", "evaluation framework", "benchmarking", "llm-as-a-judge", "offline benchmark"],
    "llm_fine_tuning": ["fine tuning", "fine-tune", "sft", "lora", "peft", "instruction tuning"],
    "distributed_systems": ["distributed systems", "ray", "spark", "high-throughput", "low-latency", "large-scale systems", "high scale"],
    "data_pipelines": ["data pipelines", "etl", "data warehouse", "streaming"],
    "embeddings": ["embedding", "embeddings", "sentence transformers", "bge", "e5"],
    "vector_search": ["vector search", "vector database", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch"]
}

COMPANY_TYPES_MAP = {
    "startup": ["startup", "early stage", "series a", "founding team", "seed"],
    "scale_up": ["scale-up", "scale up", "hypergrowth", "hyper-growth", "fast-growing"],
    "product_company": ["product company", "b2b", "b2c", "consumer internet", "software product"],
    "enterprise_saas": ["enterprise saas", "enterprise software", "b2b saas"],
    "fintech": ["fintech", "financial tech", "payments", "banking"],
    "healthtech": ["healthtech", "health-tech", "healthcare", "digital health"],
    "edtech": ["edtech", "ed-tech", "education technology"],
    "marketplace": ["marketplace", "matching platform", "two-sided"],
    "recruiting_platform": ["recruiting", "talent intelligence", "hr tech", "ats"],
}

BEHAVIORAL_MAP = {
    "communication": ["communication", "defend choices", "stakeholder management"],
    "ownership": ["ownership", "own the", "end-to-end", "accountability"],
    "fast_moving": ["fast-moving", "ships fast", "move fast", "scrappy", "bias for action"],
    "builder_mindset": ["builder mindset", "just code", "hands-on engineer", "system builder", "must code daily"],
    "ambiguity_tolerance": ["ambiguity", "not well-scoped", "changes every", "dynamic environment"],
    "customer_obsession": ["customer obsession", "user-centric", "customer-facing", "customer empathy"],
    "leadership": ["leadership", "mentorship", "cross-functional collaboration", "lead a team", "mentor"],
    "ic_focus": ["ic role", "individual contributor", "hands-on role"]
}

DISQUALIFIER_TRIGGERS = [
    (r"(not a fit|reject|disqualify|not suitable).*?(consulting|agency|services firm)", "consulting_only_background"),
    (r"(pure|only|strictly).*?(research|academic|phd)", "research_only_background"),
    (r"(no production experience|never deployed models|notebook-only work|academic-only ml work)", "no_production_ml"),
    (r"(no people managers|management).*?(without coding|no longer coding|hands-off)", "management_without_coding"),
    (r"(recent|only).*?(langchain|wrapper|prompt engineering)", "recent_llm_only_experience")
]

EVALUATION_MAP = {
    "ranking_metrics": ["ndcg", "mrr", "map"],
    "ab_testing": ["a/b test", "ab testing", "offline-to-online", "experimentation"],
    "precision": ["precision", "top candidate precision", "precision@k", "recall"],
}

DOMAIN_INFERENCE_RULES = {
    "AI/ML": ["production_ml", "llm_fine_tuning", "recommendation_systems", "ranking_systems", "embeddings"],
    "Data Infrastructure": ["data_pipelines", "vector_search"],
    "Cloud Architecture": ["distributed_systems"],
    "Search Systems": ["retrieval_systems", "vector_search"],
}


# ---------------------------------------------------------------------
# Core Pipeline Modules
# ---------------------------------------------------------------------

class SectionParser:
    """Handles the segmentation of job descriptions into semantic blocks."""
    
    @staticmethod
    def split_requirements_and_preferences(jd_lower: str) -> Tuple[str, str]:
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


class EntityExtractor:
    """Handles the extraction of raw entities, skills, and metrics from text."""
    
    @staticmethod
    def _create_robust_pattern(term: str) -> str:
        """Creates a regex pattern that cleanly handles special characters like C++, C#, .NET."""
        escaped = re.escape(term)
        if re.search(r'^\W|\W$', term):
            return r'(?<![A-Za-z0-9_])' + escaped + r'(?![A-Za-z0-9_])'
        return r'\b' + escaped + r'\b'

    @classmethod
    def extract_skills(cls, text: str) -> List[str]:
        extracted = []
        for kw, display in SKILL_DISPLAY_MAP.items():
            pattern = cls._create_robust_pattern(kw)
            if re.search(pattern, text):
                extracted.append(display)
        return list(dict.fromkeys(extracted))

    @staticmethod
    def extract_by_pattern(text_lower: str, mapping_dict: Dict[str, List[str]]) -> List[str]:
        extracted: Set[str] = set()
        for unified_label, sub_patterns in mapping_dict.items():
            for pattern in sub_patterns:
                if pattern in text_lower:
                    extracted.add(unified_label)
                    break
        return list(extracted)
        
    @staticmethod
    def extract_disqualifiers(text_lower: str) -> List[str]:
        extracted = set()
        for regex_pattern, unified_label in DISQUALIFIER_TRIGGERS:
            if re.search(regex_pattern, text_lower):
                extracted.add(unified_label)
        return list(extracted)

    @staticmethod
    def extract_experience(jd_lower: str) -> Dict[str, Any]:
        """Returns a structured experience dictionary with an explicit requirement type."""
        # 1. Range: 5-9 years, 5 to 9 years
        range_match = re.search(r"(\d+)\s*(?:[-–]|to)\s*(\d+)\s*years?", jd_lower)
        if range_match:
            min_y, max_y = float(range_match.group(1)), float(range_match.group(2))
            return {
                "type": "range", "minimum": min_y, "maximum": max_y,
                "ideal_low": min_y + 1.0, "ideal_high": max_y - 1.0
            }

        # 2. Minimum/Plus: 5+ years, minimum 5 years, at least 5 years
        plus_match = re.search(r"(?:minimum|at least)?\s*(\d+)\s*(?:\+|years?\s*or\s*more|years?\s*\+)", jd_lower)
        if not plus_match:
             plus_match = re.search(r"(?:minimum|at least)\s*(\d+)\s*years?", jd_lower)
        if plus_match:
            min_y = float(plus_match.group(1))
            return {
                "type": "minimum", "minimum": min_y, "maximum": 0.0,
                "ideal_low": min_y, "ideal_high": min_y + 2.0
            }

        # 3. Exact: 7 years experience
        exact_match = re.search(r"(\d+)\s*years?\s*experience", jd_lower)
        if exact_match:
            min_y = float(exact_match.group(1))
            return {
                "type": "exact", "minimum": min_y, "maximum": min_y,
                "ideal_low": min_y, "ideal_high": min_y
            }

        return {"type": "unspecified", "minimum": 0.0, "maximum": 0.0, "ideal_low": 0.0, "ideal_high": 0.0}

    @staticmethod
    def extract_title_and_seniority(jd_lower: str) -> Tuple[str, str]:
        job_title = "Unknown Role"
        for key, value in TITLE_MAPPING.items():
            if key in jd_lower:
                job_title = value
                break
                
        seniority_level = "mid"
        if re.search(r"\b(principal|staff)\b", jd_lower): seniority_level = "principal"
        elif re.search(r"\b(lead|manager|head)\b", jd_lower): seniority_level = "lead"
        elif re.search(r"\b(senior|sr)\b", jd_lower): seniority_level = "senior"
        elif re.search(r"\b(junior|jr|entry)\b", jd_lower): seniority_level = "junior"
        
        return job_title, seniority_level


class InferenceEngine:
    """Applies deductive logic to raw extracted entities to build the final signals and rankings."""
    
    @staticmethod
    def infer_production_ml(competencies: Set[str]) -> bool:
        """Infers production ML intent via composite competencies rather than just keywords."""
        prod_indicators = {"production_ml", "retrieval_systems", "ranking_systems", "recommendation_systems", "distributed_systems"}
        return bool(prod_indicators.intersection(competencies))
        
    @staticmethod
    def infer_domains(competencies: Set[str]) -> List[str]:
        """Infers required domains based on the capabilities requested."""
        domains = set()
        for domain, triggering_comps in DOMAIN_INFERENCE_RULES.items():
            if any(comp in competencies for comp in triggering_comps):
                domains.add(domain)
        return list(domains)

    @staticmethod
    def calculate_ranking_priorities(req_dict: Dict[str, Any]) -> Dict[str, float]:
        """Calculates dynamic priority weights based on the quantity and diversity of extracted evidence."""
        evidence_counts = {
            "semantic": len(req_dict.get("required_competencies", [])) * 1.5,
            "experience": 2.0 if req_dict.get("minimum_years", 0) > 0 else 0.5,
            "behavioral": len(req_dict.get("behavioral_requirements", [])) * 1.2,
            "integrity": 2.0, # Baseline
            "keyword": len(req_dict.get("required_skills", [])) * 0.8
        }
        
        # Ensure non-zero baseline
        total_evidence = sum(evidence_counts.values()) or 1.0
        
        priorities = {
            "semantic_alignment": round(evidence_counts["semantic"] / total_evidence, 2),
            "experience_alignment": round(evidence_counts["experience"] / total_evidence, 2),
            "behavioral_signals": round(evidence_counts["behavioral"] / total_evidence, 2),
            "integrity_signals": round(evidence_counts["integrity"] / total_evidence, 2),
            "keyword_overlap": round(evidence_counts["keyword"] / total_evidence, 2)
        }
        
        # Normalize to exactly 1.0
        diff = 1.0 - sum(priorities.values())
        priorities["semantic_alignment"] = round(priorities["semantic_alignment"] + diff, 2)
        return priorities

    @staticmethod
    def calculate_evidence_confidence(req_dict: Dict[str, Any]) -> float:
        """Confidence score based on the breadth of extracted hiring signals (evidence coverage)."""
        signals = [
            req_dict.get("job_title") != "Unknown Role",
            req_dict.get("seniority_level") != "mid",
            req_dict.get("minimum_years", 0) > 0,
            bool(req_dict.get("required_skills")),
            bool(req_dict.get("preferred_skills")),
            bool(req_dict.get("required_competencies")),
            bool(req_dict.get("behavioral_requirements")),
            bool(req_dict.get("preferred_company_types")),
            bool(req_dict.get("evaluation_priorities")),
            bool(req_dict.get("disqualifiers"))
        ]
        
        score = sum(signals) / len(signals)
        return round(min(0.98, score + 0.1), 2) # Slight floor bump for readability


# ---------------------------------------------------------------------
# JDAgent Class Implementation
# ---------------------------------------------------------------------

class JDAgent:
    """
    Semantic understanding agent designed to extract genuine hiring intent, 
    competencies, and disqualifiers from arbitrary job descriptions using a modular pipeline.
    """

    def analyze_job_description(self, jd_text: str) -> JobAnalysisResult:
        if not jd_text or not jd_text.strip():
            return JobAnalysisResult(job_requirements=self._get_empty_requirements(), confidence_score=0.0)

        jd_lower = jd_text.lower()
        
        # Stage 1: Section Parsing
        req_text, pref_text = SectionParser.split_requirements_and_preferences(jd_lower)

        # Stage 2: Entity Extraction
        job_title, seniority_level = EntityExtractor.extract_title_and_seniority(jd_lower)
        experience_band = EntityExtractor.extract_experience(jd_lower)
        
        required_competencies = EntityExtractor.extract_by_pattern(req_text, COMPETENCY_MAP)
        preferred_competencies = EntityExtractor.extract_by_pattern(pref_text, COMPETENCY_MAP)
        
        required_skills = EntityExtractor.extract_skills(req_text)
        preferred_skills = [skill for skill in EntityExtractor.extract_skills(pref_text) if skill not in required_skills]
        
        preferred_company_types = EntityExtractor.extract_by_pattern(jd_lower, COMPANY_TYPES_MAP)
        behavioral_requirements = EntityExtractor.extract_by_pattern(jd_lower, BEHAVIORAL_MAP)
        evaluation_priorities = EntityExtractor.extract_by_pattern(jd_lower, EVALUATION_MAP)
        disqualifiers = EntityExtractor.extract_disqualifiers(jd_lower)

        raw_keywords = re.findall(r"\b[a-zA-Z]{4,15}\b", jd_lower)
        unique_keywords = list(dict.fromkeys(raw_keywords))[:15]

        # Stage 3: Inference & Logic
        all_req_competencies = set(required_competencies)
        all_competencies = all_req_competencies.union(preferred_competencies)
        
        required_domains = InferenceEngine.infer_domains(all_req_competencies)
        requires_production_ml = InferenceEngine.infer_production_ml(all_req_competencies)

        ranking_intent = {
            "prefer_production_ml": requires_production_ml or InferenceEngine.infer_production_ml(set(preferred_competencies)),
            "prefer_retrieval_experience": "retrieval_systems" in required_competencies,
            "prefer_product_background": bool({"product_company", "scale_up", "enterprise_saas"}.intersection(preferred_company_types)),
            "prefer_startup_experience": "startup" in preferred_company_types,
            "prefer_hands_on_builders": "builder_mindset" in behavioral_requirements or "ic_focus" in behavioral_requirements,
            "penalize_research_only": "research_only_background" in disqualifiers,
            "penalize_management_track": "management_without_coding" in disqualifiers
        }

        # Capability Flags
        requires_retrieval_systems = "retrieval_systems" in all_req_competencies
        requires_ranking_systems = "ranking_systems" in all_req_competencies
        requires_recommendation_systems = "recommendation_systems" in all_req_competencies
        requires_embeddings = "embeddings" in all_req_competencies or "Embeddings" in required_skills
        requires_vector_search = "vector_search" in all_req_competencies
        requires_evaluation_frameworks = "evaluation_frameworks" in all_req_competencies

        # Build Interim State for priority and confidence calculations
        interim_state = {
            "job_title": job_title,
            "seniority_level": seniority_level,
            "minimum_years": experience_band["minimum"],
            "required_skills": required_skills,
            "preferred_skills": preferred_skills,
            "required_competencies": required_competencies,
            "behavioral_requirements": behavioral_requirements,
            "preferred_company_types": preferred_company_types,
            "evaluation_priorities": evaluation_priorities,
            "disqualifiers": disqualifiers
        }
        
        ranking_priorities = InferenceEngine.calculate_ranking_priorities(interim_state)
        confidence_score = InferenceEngine.calculate_evidence_confidence(interim_state)

        # Assemble Output
        req_profile = JobRequirements(
            job_title=job_title,
            seniority_level=seniority_level,
            required_skills=required_skills,
            preferred_skills=preferred_skills,
            required_domains=required_domains,
            minimum_experience=experience_band["minimum"],
            maximum_experience=experience_band["maximum"],
            keywords=unique_keywords,
            required_competencies=required_competencies,
            preferred_competencies=preferred_competencies,
            disqualifiers=disqualifiers,
            minimum_years=experience_band["minimum"],
            maximum_years=experience_band["maximum"],
            ideal_years_low=experience_band["ideal_low"],
            ideal_years_high=experience_band["ideal_high"],
            preferred_company_types=preferred_company_types,
            behavioral_requirements=behavioral_requirements,
            culture_signals=behavioral_requirements, # Aliased for backward compatibility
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

        return JobAnalysisResult(job_requirements=req_profile, confidence_score=confidence_score)

    def extract_requirements(self, jd_text: str) -> JobRequirements:
        return self.analyze_job_description(jd_text).job_requirements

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
            experience_band={"type": "unspecified", "minimum": 0.0, "maximum": 0.0, "ideal_low": 0.0, "ideal_high": 0.0},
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
            Required Skills: Python, SQL, C++, .NET, FAISS, PyTorch, Embeddings. 
            We need builders with a startup mindset who are comfortable with ambiguity.
            Nice to have: Experience with LLM fine tuning, LangChain, and recommendation systems.
            We will not accept academic-only ML work. Not a management role, must code daily.
        """,
        "DevOps": """
            Lead DevOps Engineer required. 
            7-10 years experience.
            You will own our deployment pipelines and scale our infrastructure.
            Requirements: AWS, Kubernetes, Terraform, Docker, Node.js.
            Preferred: Experience at a SaaS product company or scale-up.
            Must have excellent communication skills and be a hands-on engineer.
        """
    }

    jd_agent = JDAgent()

    print("\n=== MODULAR JD EXTRACTION PIPELINE ===\n")

    for role_name, jd_text in test_jds.items():
        result = jd_agent.analyze_job_description(jd_text)
        req = result.job_requirements

        print(f"--- {role_name} ---")
        print(f"Title            : {req.job_title} ({req.seniority_level})")
        print(f"Confidence       : {result.confidence_score}")
        print(f"Experience Band  : {req.experience_band}")
        print(f"Required Skills  : {req.required_skills}")
        print(f"Preferred Skills : {req.preferred_skills}")
        print(f"Behaviors        : {req.behavioral_requirements}")
        print(f"Req Competencies : {req.required_competencies}")
        print(f"Pref Competencies: {req.preferred_competencies}")
        print(f"Capability Flags : PROD_ML={req.requires_production_ml} | VECTOR={req.requires_vector_search}")
        print(f"Ranking Pris     : {req.ranking_priorities}")
        print(f"Disqualifiers    : {req.disqualifiers}\n")
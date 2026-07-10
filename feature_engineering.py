"""
feature_engineering.py

Feature engineering module for the Redrob AI Candidate Ranking System.

This module transforms parsed candidate profiles into
ranking-ready numerical features suitable for:

- Machine Learning models
- Learning-to-Rank pipelines
- Feature stores
- Candidate scoring systems

Includes Redrob Hackathon specific JD-aware features for the 
"Senior AI Engineer — Founding Team" role.

Dependencies:
    pandas
    numpy
    re

"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

EDUCATION_TIER_MAPPING = {
    "tier_1": 4,
    "tier_2": 3,
    "tier_3": 2,
    "tier_4": 1,
    "unknown": 0,
}

PROFICIENCY_LEVELS = [
    "beginner",
    "intermediate",
    "advanced",
    "expert",
]

PROFICIENCY_WEIGHTS = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
    "expert": 4,
}

# -----------------------------------------------------------------------------
# JD-Aware Feature Keywords (Senior AI Engineer - Founding Team)
# -----------------------------------------------------------------------------
# These dictionaries map to the explicit requirements and nice-to-haves from 
# the Redrob JD provided for the hackathon.

JD_RETRIEVAL_KWS = [
    "retrieval", "embedding", "embeddings", "bge", "e5", 
    "sentence-transformers", "hybrid search", "rag", "dense retrieval"
]

JD_RANKING_KWS = [
    "ranking", "ranker", "learning-to-rank", "ltr", 
    "xgboost", "lightgbm", "re-ranking", "reranking"
]

JD_RECOMMENDATION_KWS = [
    "recommendation", "recsys", "recommender", "personalization"
]

JD_PROD_ML_KWS = [
    "production", "deploy", "deployed", "scale", 
    "inference", "mlops", "mlflow", "drift", "latency"
]

JD_EVAL_KWS = [
    "ndcg", "mrr", "map", "a/b test", "a/b testing", 
    "offline-to-online", "correlation", "evaluation framework", 
    "offline benchmark", "offline metrics"
]

JD_VECTOR_DB_KWS = [
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", 
    "elasticsearch", "faiss", "vector database", "vector search"
]

JD_CLASSICAL_IR_KWS = [
    "bm25", "tf-idf", "tfidf", "information retrieval", 
    "inverted index", "lucene", "solr"
]

# Known pure consulting/services firms (Used to evaluate the consulting penalty)
JD_CONSULTING_FIRMS = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", 
    "capgemini", "tech mahindra", "mindtree", "hcl"
]


class FeatureEngineer:
    """
    Feature engineering pipeline for candidate ranking.

    Produces:
    - Profile Features
    - Career Features
    - Skills Features
    - Education Features
    - Engagement Features
    - Reliability Features
    - Technical Features
    - Derived Features
    - JD-Aware AI Engineer Features (Redrob Hackathon)
    """

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def extract_features(
        self,
        candidate: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extract ranking features from a candidate.

        Parameters
        ----------
        candidate : Dict[str, Any]

        Returns
        -------
        Dict[str, Any]
            Feature dictionary.
        """
        profile = candidate.get("profile", {})
        career_history = candidate.get("career_history", [])
        skills = candidate.get("skills", [])
        education = candidate.get("education", [])
        signals = candidate.get("redrob_signals", {})

        features: Dict[str, Any] = {
            "candidate_id": candidate.get("candidate_id", "")
        }

        # -------------------------------------------------------------
        # 1. Profile Features
        # -------------------------------------------------------------
        features.update(self._extract_profile_features(profile, signals))

        # -------------------------------------------------------------
        # 2. Career Features
        # -------------------------------------------------------------
        features.update(self._extract_career_features(career_history))

        # -------------------------------------------------------------
        # 3. Skills Features
        # -------------------------------------------------------------
        features.update(self._extract_skill_features(skills))

        # -------------------------------------------------------------
        # 4. Education Features
        # -------------------------------------------------------------
        features.update(self._extract_education_features(education))

        # -------------------------------------------------------------
        # 5. Engagement Features
        # -------------------------------------------------------------
        features.update(self._extract_engagement_features(signals))

        # -------------------------------------------------------------
        # 6. Reliability Features
        # -------------------------------------------------------------
        features.update(self._extract_reliability_features(signals))

        # -------------------------------------------------------------
        # 7. Technical Features
        # -------------------------------------------------------------
        features.update(self._extract_technical_features(signals))

        # -------------------------------------------------------------
        # 8. Derived Features
        # -------------------------------------------------------------
        features.update(self._extract_derived_features(features))

        # -------------------------------------------------------------
        # 9. JD-Aware Features (Hackathon Specific)
        # -------------------------------------------------------------
        features.update(
            self._extract_jd_aware_features(
                profile, career_history, skills, signals
            )
        )

        return features

    def extract_batch_features(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Extract features from multiple candidates.
        """
        logger.info("Extracting features for %s candidates", len(candidates))
        return [self.extract_features(candidate) for candidate in candidates]

    def to_dataframe(
        self,
        features: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Convert feature dictionaries to DataFrame.
        """
        df = pd.DataFrame(features)
        logger.info("Created feature dataframe with shape %s", df.shape)
        return df

    # -------------------------------------------------------------------------
    # Profile Features
    # -------------------------------------------------------------------------

    def _extract_profile_features(
        self,
        profile: Dict[str, Any],
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "years_of_experience": float(profile.get("years_of_experience", 0)),
            "profile_completeness_score": float(signals.get("profile_completeness_score", 0)),
            "open_to_work_flag": int(signals.get("open_to_work_flag", False)),
        }

    # -------------------------------------------------------------------------
    # Career Features
    # -------------------------------------------------------------------------

    def _extract_career_features(
        self,
        career_history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        durations = [role.get("duration_months", 0) for role in career_history]
        total_roles_count = len(career_history)
        total_career_duration = float(np.sum(durations))
        avg_role_duration = float(np.mean(durations)) if durations else 0.0
        current_role_duration = 0.0

        for role in career_history:
            if role.get("is_current", False):
                current_role_duration = float(role.get("duration_months", 0))
                break

        return {
            "total_roles_count": total_roles_count,
            "current_role_duration_months": current_role_duration,
            "average_role_duration_months": avg_role_duration,
            "total_career_duration_months": total_career_duration,
        }

    # -------------------------------------------------------------------------
    # Skills Features
    # -------------------------------------------------------------------------

    def _extract_skill_features(
        self,
        skills: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        total_skills = len(skills)
        proficiency_counts = {level: 0 for level in PROFICIENCY_LEVELS}
        endorsements = []
        durations = []

        for skill in skills:
            level = skill.get("proficiency", "").lower()
            if level in proficiency_counts:
                proficiency_counts[level] += 1

            endorsements.append(skill.get("endorsements", 0))
            durations.append(skill.get("duration_months", 0))

        return {
            "total_skills": total_skills,
            "beginner_skill_count": proficiency_counts["beginner"],
            "intermediate_skill_count": proficiency_counts["intermediate"],
            "advanced_skill_count": proficiency_counts["advanced"],
            "expert_skill_count": proficiency_counts["expert"],
            "total_skill_endorsements": int(np.sum(endorsements)),
            "average_skill_duration_months": float(np.mean(durations)) if durations else 0.0,
        }

    # -------------------------------------------------------------------------
    # Education Features
    # -------------------------------------------------------------------------

    def _extract_education_features(
        self,
        education: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        education_count = len(education)
        highest_tier = 0

        for edu in education:
            tier = edu.get("tier", "unknown")
            mapped = EDUCATION_TIER_MAPPING.get(tier, 0)
            highest_tier = max(highest_tier, mapped)

        return {
            "education_count": education_count,
            "highest_education_tier": highest_tier,
        }

    # -------------------------------------------------------------------------
    # Engagement Features
    # -------------------------------------------------------------------------

    def _extract_engagement_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "recruiter_response_rate": float(signals.get("recruiter_response_rate", 0)),
            "avg_response_time_hours": float(signals.get("avg_response_time_hours", 0)),
            "profile_views_received_30d": int(signals.get("profile_views_received_30d", 0)),
            "applications_submitted_30d": int(signals.get("applications_submitted_30d", 0)),
            "search_appearance_30d": int(signals.get("search_appearance_30d", 0)),
            "saved_by_recruiters_30d": int(signals.get("saved_by_recruiters_30d", 0)),
            "connection_count": int(signals.get("connection_count", 0)),
            "endorsements_received": int(signals.get("endorsements_received", 0)),
        }

    # -------------------------------------------------------------------------
    # Reliability Features
    # -------------------------------------------------------------------------

    def _extract_reliability_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "interview_completion_rate": float(signals.get("interview_completion_rate", 0)),
            "offer_acceptance_rate": float(max(signals.get("offer_acceptance_rate", 0), 0)),
            "verified_email": int(signals.get("verified_email", False)),
            "verified_phone": int(signals.get("verified_phone", False)),
            "linkedin_connected": int(signals.get("linkedin_connected", False)),
        }

    # -------------------------------------------------------------------------
    # Technical Features
    # -------------------------------------------------------------------------

    def _extract_technical_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        github_score = float(max(signals.get("github_activity_score", -1), 0))
        assessments = signals.get("skill_assessment_scores", {})
        scores = list(assessments.values())

        return {
            "github_activity_score": github_score,
            "assessment_count": len(scores),
            "average_assessment_score": float(np.mean(scores)) if scores else 0.0,
            "maximum_assessment_score": float(np.max(scores)) if scores else 0.0,
        }

    # -------------------------------------------------------------------------
    # Derived Features
    # -------------------------------------------------------------------------

    def _extract_derived_features(
        self,
        features: Dict[str, Any],
    ) -> Dict[str, float]:
        
        total_skills = max(features["total_skills"], 1)

        skill_depth_score = (
            features["beginner_skill_count"] * 1
            + features["intermediate_skill_count"] * 2
            + features["advanced_skill_count"] * 3
            + features["expert_skill_count"] * 4
        ) / total_skills

        engagement_score = np.mean([
            features["recruiter_response_rate"] * 100,
            min(features["search_appearance_30d"], 100),
            min(features["saved_by_recruiters_30d"] * 10, 100),
            min(features["profile_views_received_30d"], 100),
            min(features["connection_count"] / 10, 100),
        ])

        reliability_score = np.mean([
            features["interview_completion_rate"] * 100,
            features["offer_acceptance_rate"] * 100,
            features["verified_email"] * 100,
            features["verified_phone"] * 100,
            features["linkedin_connected"] * 100,
        ])

        technical_strength_score = np.mean([
            features["github_activity_score"],
            features["average_assessment_score"],
            features["maximum_assessment_score"],
        ])

        return {
            "skill_depth_score": round(float(skill_depth_score), 4),
            "engagement_score": round(float(engagement_score), 4),
            "reliability_score": round(float(reliability_score), 4),
            "technical_strength_score": round(float(technical_strength_score), 4),
        }

    # -------------------------------------------------------------------------
    # JD-Aware Hackathon Features
    # -------------------------------------------------------------------------

    def _score_keywords(self, text: str, keywords: List[str], max_hits: int) -> float:
        """
        Helper method to score keyword presence within a text block.
        Calculates score by finding distinct keyword matches up to max_hits.
        """
        hits = 0
        for kw in keywords:
            # Word boundary matching to avoid matching partial strings 
            # (e.g. 'map' inside 'mapping')
            if re.search(r'\b' + re.escape(kw) + r'(s)?\b', text):
                hits += 1
                
        return min(100.0, (hits / max_hits) * 100.0)

    def _extract_jd_aware_features(
        self,
        profile: Dict[str, Any],
        career_history: List[Dict[str, Any]],
        skills: List[Dict[str, Any]],
        signals: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Extract JD-specific features for the Senior AI Engineer role.
        Combines semantic profile text matching and specific business rules
        outlined in the Redrob challenge job description.
        """
        # 1. Aggregate text for semantic keyword matching
        summary_text = str(profile.get("summary", "")).lower()
        skills_text = " ".join([str(s.get("name", "")).lower() for s in skills])
        career_text = " ".join([
            str(c.get("description", "")).lower() + " " + str(c.get("title", "")).lower() 
            for c in career_history
        ])
        
        full_text = f"{summary_text} {skills_text} {career_text}"

        # -------------------------------------------------------------
        # NLP / IR Domain Match Scores
        # -------------------------------------------------------------
        
        # JD explicitly asks for "Production experience with embeddings-based retrieval systems"
        retrieval_experience_score = self._score_keywords(full_text, JD_RETRIEVAL_KWS, max_hits=3)
        
        # JD explicitly asks for "evaluation frameworks for ranking systems"
        ranking_system_score = self._score_keywords(full_text, JD_RANKING_KWS, max_hits=2)
        
        # Strongly correlated with the work defined in the JD
        recommendation_system_score = self._score_keywords(full_text, JD_RECOMMENDATION_KWS, max_hits=1)
        
        # "Production experience with vector databases or hybrid search infrastructure"
        vector_search_score = self._score_keywords(full_text, JD_VECTOR_DB_KWS, max_hits=2)
        
        # "designing evaluation frameworks... offline-to-online correlation, A/B test"
        evaluation_framework_score = self._score_keywords(full_text, JD_EVAL_KWS, max_hits=3)
        
        # "We need people who understood retrieval and ranking before it became fashionable"
        classical_ir_score = self._score_keywords(full_text, JD_CLASSICAL_IR_KWS, max_hits=2)
        
        # "without any production deployment — we will not move forward"
        production_ml_score = self._score_keywords(full_text, JD_PROD_ML_KWS, max_hits=3)

        # -------------------------------------------------------------
        # Career & Company Type Patterns
        # -------------------------------------------------------------
        
        consulting_only_penalty = 0.0
        product_company_score = 0.0
        startup_experience_score = 0.0
        research_only_penalty = 0.0
        hands_on_engineering_score = 100.0

        if career_history:
            companies = [str(role.get("company", "")).lower() for role in career_history]
            company_sizes = [str(role.get("company_size", "")) for role in career_history]
            titles = [str(role.get("title", "")).lower() for role in career_history]
            
            # "People who have only worked at consulting firms in their entire career."
            # Only apply penalty if ALL companies are in the block list.
            if all(any(firm in comp for firm in JD_CONSULTING_FIRMS) for comp in companies):
                consulting_only_penalty = 100.0
            else:
                # If they have mixed or purely non-consulting, reward them as product/startup experience
                product_company_score = 100.0
                
            # Detect small/early-stage startup experience
            if any(size in ["1-10", "11-50", "51-200"] for size in company_sizes):
                startup_experience_score = 100.0

            # "If you've spent your career in pure research environments... without any production deployment"
            is_pure_research = all("research" in t or "academic" in t or "postdoc" in t or "phd" in t for t in titles)
            if is_pure_research and production_ml_score == 0.0:
                research_only_penalty = 100.0

            # "senior engineer who hasn't written production code in the last 18 months... moved into architecture"
            for role in career_history:
                if role.get("is_current", False):
                    curr_title = str(role.get("title", "")).lower()
                    curr_duration = float(role.get("duration_months", 0))
                    
                    is_mgmt_or_arch = any(kw in curr_title for kw in ["architect", "manager", "lead", "director", "head", "vp"])
                    is_eng = any(kw in curr_title for kw in ["engineer", "developer", "programmer"])
                    
                    # If they've been in a pure management/architecture role for > 18 months, penalize
                    if is_mgmt_or_arch and not is_eng and curr_duration > 18:
                        hands_on_engineering_score = 0.0
                    break

        # -------------------------------------------------------------
        # Availability & Market Signal Scores
        # -------------------------------------------------------------
        
        # "We'd love sub-30-day notice. We can buy out up to 30 days... 30+ day notice gets higher bar"
        notice_period = float(signals.get("notice_period_days", 90))
        if notice_period <= 30:
            notice_score = 100.0
        else:
            # Scale down linearly from 30 days up to 90 days. Cap at 0.
            notice_score = max(0.0, 100.0 - ((notice_period - 30) / 60.0) * 100.0)
            
        # Incorporate recruiter responsiveness as an availability proxy
        response_rate = float(signals.get("recruiter_response_rate", 0)) * 100.0
        
        # Final availability score blends notice period constraints with actual platform responsiveness
        candidate_availability_score = (notice_score * 0.6) + (response_rate * 0.4)

        # "Active on Redrob platform (or has clear signal of being in the job market)"
        saves = float(signals.get("saved_by_recruiters_30d", 0))
        views = float(signals.get("profile_views_received_30d", 0))
        
        # Proxy for market desirability: cap at 15 saves or 150 views to normalize to 100
        recruiter_market_signal_score = min(100.0, (saves / 15.0 * 50.0) + (views / 150.0 * 50.0))

        return {
            "retrieval_experience_score": round(retrieval_experience_score, 2),
            "ranking_system_score": round(ranking_system_score, 2),
            "recommendation_system_score": round(recommendation_system_score, 2),
            "production_ml_score": round(production_ml_score, 2),
            "evaluation_framework_score": round(evaluation_framework_score, 2),
            "vector_search_score": round(vector_search_score, 2),
            "product_company_score": round(product_company_score, 2),
            "startup_experience_score": round(startup_experience_score, 2),
            "consulting_only_penalty": round(consulting_only_penalty, 2),
            "research_only_penalty": round(research_only_penalty, 2),
            "candidate_availability_score": round(candidate_availability_score, 2),
            "classical_ir_score": round(classical_ir_score, 2),
            "hands_on_engineering_score": round(hands_on_engineering_score, 2),
            "recruiter_market_signal_score": round(recruiter_market_signal_score, 2),
        }

# -----------------------------------------------------------------------------
# Example Usage
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Example demonstrating usage with parsed
    candidate records from CandidateParser.
    """

    parsed_candidate = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "years_of_experience": 6.9,
            "summary": "Building embeddings-based retrieval systems and fine-tuning LLMs in production. Heavily used Pinecone and Weaviate."
        },
        "career_history": [
            {
                "title": "Senior AI Engineer",
                "company": "Swiggy",
                "company_size": "5001-10000",
                "duration_months": 27,
                "is_current": True,
                "description": "Built ranking systems using XGBoost and LightGBM. Monitored NDCG and offline-to-online correlation."
            }
        ],
        "skills": [
            {
                "name": "Python",
                "proficiency": "advanced",
                "endorsements": 25,
                "duration_months": 48,
            },
            {
                "name": "FAISS",
                "proficiency": "advanced",
                "endorsements": 12,
                "duration_months": 36,
            }
        ],
        "education": [
            {
                "tier": "tier_3",
            }
        ],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "open_to_work_flag": True,
            "recruiter_response_rate": 0.85,
            "avg_response_time_hours": 12,
            "profile_views_received_30d": 150,
            "applications_submitted_30d": 4,
            "search_appearance_30d": 210,
            "saved_by_recruiters_30d": 18,
            "connection_count": 450,
            "endorsements_received": 60,
            "interview_completion_rate": 0.94,
            "offer_acceptance_rate": 0.82,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
            "github_activity_score": 88,
            "notice_period_days": 15,
            "skill_assessment_scores": {
                "Python": 91,
                "FAISS": 86,
            },
        },
    }

    engineer = FeatureEngineer()

    features = engineer.extract_features(parsed_candidate)

    print("\nFeature Dictionary:\n")
    for key, value in features.items():
        if "score" in key or "penalty" in key:
            print(f"{key}: {value}")

    df = engineer.to_dataframe([features])

    print("\nFeature DataFrame:\n")
    print(df.head())


if __name__ == "__main__":
    main()
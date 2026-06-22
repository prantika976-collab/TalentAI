"""
feature_engineering.py

Feature engineering module for the Redrob AI Candidate Ranking System.

This module transforms parsed candidate profiles into
ranking-ready numerical features suitable for:

- Machine Learning models
- Learning-to-Rank pipelines
- Feature stores
- Candidate scoring systems

Dependencies:
    pandas
    numpy

"""

from __future__ import annotations

import logging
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
        # Profile Features
        # -------------------------------------------------------------

        features.update(
            self._extract_profile_features(
                profile,
                signals,
            )
        )

        # -------------------------------------------------------------
        # Career Features
        # -------------------------------------------------------------

        features.update(
            self._extract_career_features(
                career_history
            )
        )

        # -------------------------------------------------------------
        # Skills Features
        # -------------------------------------------------------------

        features.update(
            self._extract_skill_features(
                skills
            )
        )

        # -------------------------------------------------------------
        # Education Features
        # -------------------------------------------------------------

        features.update(
            self._extract_education_features(
                education
            )
        )

        # -------------------------------------------------------------
        # Engagement Features
        # -------------------------------------------------------------

        features.update(
            self._extract_engagement_features(
                signals
            )
        )

        # -------------------------------------------------------------
        # Reliability Features
        # -------------------------------------------------------------

        features.update(
            self._extract_reliability_features(
                signals
            )
        )

        # -------------------------------------------------------------
        # Technical Features
        # -------------------------------------------------------------

        features.update(
            self._extract_technical_features(
                signals
            )
        )

        # -------------------------------------------------------------
        # Derived Features
        # -------------------------------------------------------------

        features.update(
            self._extract_derived_features(
                features
            )
        )

        return features

    def extract_batch_features(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Extract features from multiple candidates.

        Parameters
        ----------
        candidates : List[Dict[str, Any]]

        Returns
        -------
        List[Dict[str, Any]]
        """
        logger.info(
            "Extracting features for %s candidates",
            len(candidates),
        )

        return [
            self.extract_features(candidate)
            for candidate in candidates
        ]

    def to_dataframe(
        self,
        features: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """
        Convert feature dictionaries to DataFrame.

        Parameters
        ----------
        features : List[Dict[str, Any]]

        Returns
        -------
        pd.DataFrame
        """
        df = pd.DataFrame(features)

        logger.info(
            "Created feature dataframe with shape %s",
            df.shape,
        )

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
            "years_of_experience": float(
                profile.get(
                    "years_of_experience",
                    0,
                )
            ),
            "profile_completeness_score": float(
                signals.get(
                    "profile_completeness_score",
                    0,
                )
            ),
            "open_to_work_flag": int(
                signals.get(
                    "open_to_work_flag",
                    False,
                )
            ),
        }

    # -------------------------------------------------------------------------
    # Career Features
    # -------------------------------------------------------------------------

    def _extract_career_features(
        self,
        career_history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        durations = [
            role.get(
                "duration_months",
                0,
            )
            for role in career_history
        ]

        total_roles_count = len(career_history)

        total_career_duration = float(
            np.sum(durations)
        )

        avg_role_duration = (
            float(np.mean(durations))
            if durations
            else 0.0
        )

        current_role_duration = 0.0

        for role in career_history:
            if role.get("is_current", False):
                current_role_duration = float(
                    role.get(
                        "duration_months",
                        0,
                    )
                )
                break

        return {
            "total_roles_count": total_roles_count,
            "current_role_duration_months":
                current_role_duration,
            "average_role_duration_months":
                avg_role_duration,
            "total_career_duration_months":
                total_career_duration,
        }

    # -------------------------------------------------------------------------
    # Skills Features
    # -------------------------------------------------------------------------

    def _extract_skill_features(
        self,
        skills: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        total_skills = len(skills)

        proficiency_counts = {
            level: 0
            for level in PROFICIENCY_LEVELS
        }

        endorsements = []
        durations = []

        for skill in skills:
            level = skill.get(
                "proficiency",
                "",
            ).lower()

            if level in proficiency_counts:
                proficiency_counts[level] += 1

            endorsements.append(
                skill.get(
                    "endorsements",
                    0,
                )
            )

            durations.append(
                skill.get(
                    "duration_months",
                    0,
                )
            )

        return {
            "total_skills": total_skills,
            "beginner_skill_count":
                proficiency_counts["beginner"],
            "intermediate_skill_count":
                proficiency_counts["intermediate"],
            "advanced_skill_count":
                proficiency_counts["advanced"],
            "expert_skill_count":
                proficiency_counts["expert"],
            "total_skill_endorsements":
                int(np.sum(endorsements)),
            "average_skill_duration_months":
                float(np.mean(durations))
                if durations
                else 0.0,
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
            tier = edu.get(
                "tier",
                "unknown",
            )

            mapped = EDUCATION_TIER_MAPPING.get(
                tier,
                0,
            )

            highest_tier = max(
                highest_tier,
                mapped,
            )

        return {
            "education_count":
                education_count,
            "highest_education_tier":
                highest_tier,
        }

    # -------------------------------------------------------------------------
    # Engagement Features
    # -------------------------------------------------------------------------

    def _extract_engagement_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "recruiter_response_rate":
                float(
                    signals.get(
                        "recruiter_response_rate",
                        0,
                    )
                ),
            "avg_response_time_hours":
                float(
                    signals.get(
                        "avg_response_time_hours",
                        0,
                    )
                ),
            "profile_views_received_30d":
                int(
                    signals.get(
                        "profile_views_received_30d",
                        0,
                    )
                ),
            "applications_submitted_30d":
                int(
                    signals.get(
                        "applications_submitted_30d",
                        0,
                    )
                ),
            "search_appearance_30d":
                int(
                    signals.get(
                        "search_appearance_30d",
                        0,
                    )
                ),
            "saved_by_recruiters_30d":
                int(
                    signals.get(
                        "saved_by_recruiters_30d",
                        0,
                    )
                ),
            "connection_count":
                int(
                    signals.get(
                        "connection_count",
                        0,
                    )
                ),
            "endorsements_received":
                int(
                    signals.get(
                        "endorsements_received",
                        0,
                    )
                ),
        }

    # -------------------------------------------------------------------------
    # Reliability Features
    # -------------------------------------------------------------------------

    def _extract_reliability_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "interview_completion_rate":
                float(
                    signals.get(
                        "interview_completion_rate",
                        0,
                    )
                ),
            "offer_acceptance_rate":
                float(
                    max(
                        signals.get(
                            "offer_acceptance_rate",
                            0,
                        ),
                        0,
                    )
                ),
            "verified_email":
                int(
                    signals.get(
                        "verified_email",
                        False,
                    )
                ),
            "verified_phone":
                int(
                    signals.get(
                        "verified_phone",
                        False,
                    )
                ),
            "linkedin_connected":
                int(
                    signals.get(
                        "linkedin_connected",
                        False,
                    )
                ),
        }

    # -------------------------------------------------------------------------
    # Technical Features
    # -------------------------------------------------------------------------

    def _extract_technical_features(
        self,
        signals: Dict[str, Any],
    ) -> Dict[str, Any]:
        github_score = float(
            max(
                signals.get(
                    "github_activity_score",
                    -1,
                ),
                0,
            )
        )

        assessments = signals.get(
            "skill_assessment_scores",
            {},
        )

        scores = list(
            assessments.values()
        )

        return {
            "github_activity_score":
                github_score,
            "assessment_count":
                len(scores),
            "average_assessment_score":
                float(np.mean(scores))
                if scores
                else 0.0,
            "maximum_assessment_score":
                float(np.max(scores))
                if scores
                else 0.0,
        }

    # -------------------------------------------------------------------------
    # Derived Features
    # -------------------------------------------------------------------------

    def _extract_derived_features(
        self,
        features: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Derived Feature Definitions
        ---------------------------

        skill_depth_score
            Weighted skill proficiency score:

            beginner     = 1
            intermediate = 2
            advanced     = 3
            expert       = 4

            Normalized by total skills.

        engagement_score
            Average of normalized engagement metrics:
                recruiter_response_rate
                search_appearance_30d
                saved_by_recruiters_30d
                profile_views_received_30d
                connection_count

        reliability_score
            Average of:
                interview_completion_rate
                offer_acceptance_rate
                verified_email
                verified_phone
                linkedin_connected

        technical_strength_score
            Average of:
                github_activity_score
                average_assessment_score
                maximum_assessment_score

            Scaled to 0-100.
        """

        total_skills = max(
            features["total_skills"],
            1,
        )

        skill_depth_score = (
            features["beginner_skill_count"] * 1
            + features[
                "intermediate_skill_count"
            ] * 2
            + features[
                "advanced_skill_count"
            ] * 3
            + features[
                "expert_skill_count"
            ] * 4
        ) / total_skills

        engagement_score = np.mean(
            [
                features[
                    "recruiter_response_rate"
                ] * 100,
                min(
                    features[
                        "search_appearance_30d"
                    ],
                    100,
                ),
                min(
                    features[
                        "saved_by_recruiters_30d"
                    ]
                    * 10,
                    100,
                ),
                min(
                    features[
                        "profile_views_received_30d"
                    ],
                    100,
                ),
                min(
                    features[
                        "connection_count"
                    ]
                    / 10,
                    100,
                ),
            ]
        )

        reliability_score = np.mean(
            [
                features[
                    "interview_completion_rate"
                ]
                * 100,
                features[
                    "offer_acceptance_rate"
                ]
                * 100,
                features[
                    "verified_email"
                ]
                * 100,
                features[
                    "verified_phone"
                ]
                * 100,
                features[
                    "linkedin_connected"
                ]
                * 100,
            ]
        )

        technical_strength_score = np.mean(
            [
                features[
                    "github_activity_score"
                ],
                features[
                    "average_assessment_score"
                ],
                features[
                    "maximum_assessment_score"
                ],
            ]
        )

        return {
            "skill_depth_score":
                round(
                    float(
                        skill_depth_score
                    ),
                    4,
                ),
            "engagement_score":
                round(
                    float(
                        engagement_score
                    ),
                    4,
                ),
            "reliability_score":
                round(
                    float(
                        reliability_score
                    ),
                    4,
                ),
            "technical_strength_score":
                round(
                    float(
                        technical_strength_score
                    ),
                    4,
                ),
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
        },
        "career_history": [
            {
                "duration_months": 27,
                "is_current": True,
            },
            {
                "duration_months": 55,
                "is_current": False,
            },
        ],
        "skills": [
            {
                "name": "Python",
                "proficiency": "advanced",
                "endorsements": 25,
                "duration_months": 48,
            },
            {
                "name": "Spark",
                "proficiency": "advanced",
                "endorsements": 12,
                "duration_months": 36,
            },
            {
                "name": "SQL",
                "proficiency": "expert",
                "endorsements": 30,
                "duration_months": 60,
            },
        ],
        "education": [
            {
                "tier": "tier_3",
            }
        ],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "open_to_work_flag": True,
            "recruiter_response_rate": 0.78,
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
            "skill_assessment_scores": {
                "Python": 91,
                "SQL": 86,
                "Spark": 84,
            },
        },
    }

    engineer = FeatureEngineer()

    features = engineer.extract_features(
        parsed_candidate
    )

    print("\nFeature Dictionary:\n")
    print(features)

    df = engineer.to_dataframe(
        [features]
    )

    print("\nFeature DataFrame:\n")
    print(df.head())


if __name__ == "__main__":
    main()
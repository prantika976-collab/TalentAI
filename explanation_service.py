"""
explanation_service.py

Purpose
-------
Generate recruiter-friendly explanations for candidate rankings
within the TalentMatch AI Candidate Ranking System.

Repository Location
-------------------
services/explanation_service.py

Position in Pipeline
--------------------
After:
    - final_ranker.py
    - ranking_service.py
    - profile_validator.py
    - anomaly_checker.py
    - honeypot_detector.py

Before:
    - api/routes.py
    - future explanation_agent.py

This service produces deterministic, recruiter-facing
candidate explanations without using external APIs or LLMs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from ranking_service import RankingService
except ImportError:
    RankingService = None

try:
    from profile_validator import ProfileValidator
except ImportError:
    ProfileValidator = None

try:
    from anomaly_checker import AnomalyChecker
except ImportError:
    AnomalyChecker = None

try:
    from honeypot_detector import HoneypotDetector
except ImportError:
    HoneypotDetector = None


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )


# ---------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------


@dataclass(slots=True)
class CandidateExplanation:
    """
    Recruiter-facing candidate explanation.
    """

    candidate_id: str
    overall_score: float

    summary: str

    strengths: List[str] = field(
        default_factory=list
    )

    weaknesses: List[str] = field(
        default_factory=list
    )

    recommendations: List[str] = field(
        default_factory=list
    )

    semantic_score: float = 0.0
    skill_score: float = 0.0
    experience_score: float = 0.0
    behavior_score: float = 0.0
    integrity_score: float = 0.0

    profile_validation_score: float = 0.0
    anomaly_risk: float = 0.0
    honeypot_risk: float = 0.0


# ---------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------


class ExplanationService:
    """
    Generates recruiter-friendly explanations
    for ranked candidates.
    """

    def __init__(
        self,
        ranking_service: Optional[
            RankingService
        ] = None,
        profile_validator: Optional[
            ProfileValidator
        ] = None,
        anomaly_checker: Optional[
            AnomalyChecker
        ] = None,
        honeypot_detector: Optional[
            HoneypotDetector
        ] = None,
    ) -> None:
        """
        Initialize service dependencies.
        """

        self.ranking_service = (
            ranking_service
        )

        self.profile_validator = (
            profile_validator
        )

        self.anomaly_checker = (
            anomaly_checker
        )

        self.honeypot_detector = (
            honeypot_detector
        )

        logger.info(
            "ExplanationService initialized."
        )

    # -------------------------------------------------------------
    # Public APIs
    # -------------------------------------------------------------

    def generate_explanation(
        self,
        candidate: Any,
        job_description: str,
        ranking_result: Optional[Any] = None,
    ) -> CandidateExplanation:
        """
        Generate explanation for a candidate.

        Parameters
        ----------
        candidate : Any

        job_description : str

        ranking_result : Optional[Any]

        Returns
        -------
        CandidateExplanation
        """

        try:
            candidate_id = (
                self._candidate_id(
                    candidate
                )
            )

            if (
                ranking_result is None
                and self.ranking_service
            ):
                ranking_result = (
                    self.ranking_service
                    .rank_candidate(
                        candidate,
                        job_description,
                    )
                )

            (
                semantic_score,
                skill_score,
                experience_score,
                behavior_score,
                integrity_score,
                overall_score,
            ) = self._extract_scores(
                ranking_result
            )

            profile_score = (
                self._profile_score(
                    candidate
                )
            )

            anomaly_risk = (
                self._anomaly_risk(
                    candidate
                )
            )

            honeypot_risk = (
                self._honeypot_risk(
                    candidate
                )
            )

            strengths = (
                self._derive_strengths(
                    semantic_score,
                    skill_score,
                    experience_score,
                    behavior_score,
                    integrity_score,
                    profile_score,
                )
            )

            weaknesses = (
                self._derive_weaknesses(
                    semantic_score,
                    skill_score,
                    experience_score,
                    behavior_score,
                    integrity_score,
                    profile_score,
                    anomaly_risk,
                    honeypot_risk,
                )
            )

            recommendations = (
                self._derive_recommendations(
                    overall_score,
                    integrity_score,
                    anomaly_risk,
                    honeypot_risk,
                )
            )

            summary = (
                self._generate_summary(
                    strengths,
                    weaknesses,
                    semantic_score,
                    skill_score,
                    experience_score,
                    integrity_score,
                )
            )

            return CandidateExplanation(
                candidate_id=
                candidate_id,
                overall_score=
                overall_score,
                summary=
                summary,
                strengths=
                strengths,
                weaknesses=
                weaknesses,
                recommendations=
                recommendations,
                semantic_score=
                semantic_score,
                skill_score=
                skill_score,
                experience_score=
                experience_score,
                behavior_score=
                behavior_score,
                integrity_score=
                integrity_score,
                profile_validation_score=
                profile_score,
                anomaly_risk=
                anomaly_risk,
                honeypot_risk=
                honeypot_risk,
            )

        except Exception as exc:
            logger.exception(
                "Explanation generation "
                "failed."
            )

            raise RuntimeError(
                "Failed to generate "
                "candidate explanation."
            ) from exc

    def generate_batch_explanations(
        self,
        candidates: List[Any],
        job_description: str,
        ranking_results:
        Optional[List[Any]] = None,
    ) -> List[
        CandidateExplanation
    ]:
        """
        Generate explanations for
        multiple candidates.
        """

        explanations = []

        ranking_lookup = {}

        if ranking_results:
            ranking_lookup = {
                getattr(
                    r,
                    "candidate_id",
                    "",
                ): r
                for r in ranking_results
            }

        for candidate in candidates:

            cid = self._candidate_id(
                candidate
            )

            explanation = (
                self.generate_explanation(
                    candidate=
                    candidate,
                    job_description=
                    job_description,
                    ranking_result=
                    ranking_lookup.get(
                        cid
                    ),
                )
            )

            explanations.append(
                explanation
            )

        return explanations

    def ranked_explanations(
        self,
        candidates: List[Any],
        job_description: str,
    ) -> List[
        CandidateExplanation
    ]:
        """
        Execute ranking pipeline and
        generate explanations.
        """

        if (
            self.ranking_service
            is None
        ):
            raise RuntimeError(
                "RankingService "
                "dependency missing."
            )

        ranking_results = (
            self.ranking_service
            .rank_candidates(
                candidates,
                job_description,
            )
        )

        return (
            self
            .generate_batch_explanations(
                candidates=
                candidates,
                job_description=
                job_description,
                ranking_results=
                ranking_results,
            )
        )

    def get_statistics(
        self,
        explanations:
        List[
            CandidateExplanation
        ],
    ) -> Dict[str, float]:
        """
        Compute explanation statistics.
        """

        if not explanations:
            return {
                "mean_score": 0.0,
                "median_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "std_score": 0.0,
            }

        scores = [
            e.overall_score
            for e in explanations
        ]

        return {
            "mean_score":
            round(
                float(
                    mean(scores)
                ),
                2,
            ),
            "median_score":
            round(
                float(
                    median(scores)
                ),
                2,
            ),
            "max_score":
            round(
                float(
                    max(scores)
                ),
                2,
            ),
            "min_score":
            round(
                float(
                    min(scores)
                ),
                2,
            ),
            "std_score":
            round(
                float(
                    np.std(scores)
                ),
                2,
            ),
        }

    # -------------------------------------------------------------
    # Score Extraction
    # -------------------------------------------------------------

    def _extract_scores(
        self,
        ranking_result: Any,
    ) -> tuple:
        """
        Extract ranking scores.
        """

        if ranking_result is None:
            return (
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
            )

        return (
            float(
                getattr(
                    ranking_result,
                    "semantic_score",
                    50.0,
                )
            ),
            float(
                getattr(
                    ranking_result,
                    "skill_score",
                    50.0,
                )
            ),
            float(
                getattr(
                    ranking_result,
                    "experience_score",
                    50.0,
                )
            ),
            float(
                getattr(
                    ranking_result,
                    "behavior_score",
                    50.0,
                )
            ),
            float(
                getattr(
                    ranking_result,
                    "integrity_score",
                    50.0,
                )
            ),
            float(
                getattr(
                    ranking_result,
                    "final_score",
                    50.0,
                )
            ),
        )

    # -------------------------------------------------------------
    # Validation Signals
    # -------------------------------------------------------------

    def _profile_score(
        self,
        candidate: Any,
    ) -> float:

        try:

            if (
                self.profile_validator
                is None
            ):
                return 50.0

            result = (
                self.profile_validator
                .validate_candidate(
                    candidate
                )
            )

            return float(
                getattr(
                    result,
                    "overall_validation_score",
                    50.0,
                )
            )

        except Exception:
            return 50.0

    def _anomaly_risk(
        self,
        candidate: Any,
    ) -> float:

        try:

            if (
                self.anomaly_checker
                is None
            ):
                return 0.0

            result = (
                self.anomaly_checker
                .check_candidate(
                    candidate
                )
            )

            return float(
                getattr(
                    result,
                    "anomaly_risk",
                    0.0,
                )
            )

        except Exception:
            return 0.0

    def _honeypot_risk(
        self,
        candidate: Any,
    ) -> float:

        try:

            if (
                self.honeypot_detector
                is None
            ):
                return 0.0

            result = (
                self.honeypot_detector
                .check_candidate(
                    candidate
                )
            )

            return float(
                getattr(
                    result,
                    "honeypot_risk",
                    0.0,
                )
            )

        except Exception:
            return 0.0

    # -------------------------------------------------------------
    # Explanation Logic
    # -------------------------------------------------------------

    def _derive_strengths(
        self,
        semantic: float,
        skill: float,
        experience: float,
        behavior: float,
        integrity: float,
        profile: float,
    ) -> List[str]:

        strengths = []

        if semantic >= 75:
            strengths.append(
                "Strong semantic alignment"
            )

        if skill >= 75:
            strengths.append(
                "Relevant technical skills"
            )

        if experience >= 75:
            strengths.append(
                "Strong experience match"
            )

        if behavior >= 75:
            strengths.append(
                "Highly engaged candidate"
            )

        if integrity >= 75:
            strengths.append(
                "High integrity indicators"
            )

        if profile >= 75:
            strengths.append(
                "Well validated profile"
            )

        return strengths

    def _derive_weaknesses(
        self,
        semantic: float,
        skill: float,
        experience: float,
        behavior: float,
        integrity: float,
        profile: float,
        anomaly: float,
        honeypot: float,
    ) -> List[str]:

        weaknesses = []

        if semantic < 50:
            weaknesses.append(
                "Low semantic alignment"
            )

        if skill < 50:
            weaknesses.append(
                "Skill gaps detected"
            )

        if experience < 50:
            weaknesses.append(
                "Limited experience match"
            )

        if behavior < 50:
            weaknesses.append(
                "Low recruiter engagement"
            )

        if integrity < 50:
            weaknesses.append(
                "Integrity concerns"
            )

        if profile < 50:
            weaknesses.append(
                "Weak profile validation"
            )

        if anomaly > 50:
            weaknesses.append(
                "Potential profile inconsistencies"
            )

        if honeypot > 50:
            weaknesses.append(
                "Possible fraud indicators"
            )

        return weaknesses

    def _derive_recommendations(
        self,
        overall: float,
        integrity: float,
        anomaly: float,
        honeypot: float,
    ) -> List[str]:

        recommendations = []

        if overall >= 85:
            recommendations.append(
                "Proceed to technical interview"
            )

        elif overall >= 70:
            recommendations.append(
                "Suitable for recruiter screening"
            )

        elif overall >= 50:
            recommendations.append(
                "Requires additional evaluation"
            )

        else:
            recommendations.append(
                "Low priority candidate"
            )

        if anomaly > 50:
            recommendations.append(
                "Manual profile review recommended"
            )

        if honeypot > 50:
            recommendations.append(
                "Potential fraud indicators detected"
            )

        if integrity < 50:
            recommendations.append(
                "Exercise caution during review"
            )

        return recommendations

    def _generate_summary(
        self,
        strengths: List[str],
        weaknesses: List[str],
        semantic: float,
        skill: float,
        experience: float,
        integrity: float,
    ) -> str:

        summary_parts = []

        if (
            semantic >= 75
            and skill >= 75
        ):
            summary_parts.append(
                "Strong role alignment"
            )

        if experience >= 75:
            summary_parts.append(
                "relevant experience"
            )

        if integrity >= 75:
            summary_parts.append(
                "high integrity indicators"
            )

        if not summary_parts:
            summary_parts.append(
                "mixed candidate profile"
            )

        summary = (
            "Candidate demonstrates "
            + ", ".join(
                summary_parts
            )
            + "."
        )

        if weaknesses:
            summary += (
                " Review highlighted "
                "some risk areas."
            )

        return summary

    # -------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------

    @staticmethod
    def _candidate_id(
        candidate: Any,
    ) -> str:

        if isinstance(
            candidate,
            dict,
        ):
            return str(
                candidate.get(
                    "candidate_id",
                    "unknown",
                )
            )

        return str(
            getattr(
                candidate,
                "candidate_id",
                "unknown",
            )
        )


# ---------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------

if __name__ == "__main__":

    class MockRankingResult:

        def __init__(
            self,
            cid,
            final_score,
            semantic,
            skill,
            experience,
            behavior,
            integrity,
        ):
            self.candidate_id = cid
            self.final_score = (
                final_score
            )
            self.semantic_score = (
                semantic
            )
            self.skill_score = (
                skill
            )
            self.experience_score = (
                experience
            )
            self.behavior_score = (
                behavior
            )
            self.integrity_score = (
                integrity
            )

    candidates = [
        {
            "candidate_id":
            "C001"
        },
        {
            "candidate_id":
            "C002"
        },
        {
            "candidate_id":
            "C003"
        },
    ]

    ranking_results = [
        MockRankingResult(
            "C001",
            92,
            90,
            95,
            88,
            85,
            91,
        ),
        MockRankingResult(
            "C002",
            68,
            65,
            70,
            60,
            55,
            70,
        ),
        MockRankingResult(
            "C003",
            42,
            35,
            40,
            45,
            30,
            35,
        ),
    ]

    service = (
        ExplanationService()
    )

    explanations = (
        service
        .generate_batch_explanations(
            candidates=
            candidates,
            job_description=
            "Senior Backend Engineer",
            ranking_results=
            ranking_results,
        )
    )

    print(
        "\n=== EXPLANATIONS ===\n"
    )

    for exp in explanations:

        print(
            f"\nCandidate: "
            f"{exp.candidate_id}"
        )

        print(
            f"Score: "
            f"{exp.overall_score}"
        )

        print(
            f"Summary: "
            f"{exp.summary}"
        )

        print(
            f"Strengths: "
            f"{exp.strengths}"
        )

        print(
            f"Weaknesses: "
            f"{exp.weaknesses}"
        )

        print(
            f"Recommendations: "
            f"{exp.recommendations}"
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        service.get_statistics(
            explanations
        )
    )

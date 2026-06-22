"""
integrity_score.py

Production-quality integrity scoring module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Evaluates candidate trustworthiness, profile integrity,
verification status, and anomaly risk.

Question Answered
-----------------
"Can this candidate's profile and assessment data
be trusted?"

Output
------
Integrity Score (0-100)

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List

import numpy as np

try:
    from candidate_parser import CandidateProfile
except ImportError:
    CandidateProfile = dict

# ---------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

DEFAULT_SIGNAL_VALUE = 50.0

PROFILE_VERIFIED_WEIGHT = 0.20
IDENTITY_VERIFIED_WEIGHT = 0.20
RESUME_CONSISTENCY_WEIGHT = 0.20
ASSESSMENT_INTEGRITY_WEIGHT = 0.20
ACTIVITY_TRUST_WEIGHT = 0.10
ANOMALY_WEIGHT = 0.10

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class IntegrityScoreResult:
    """
    Integrity scoring result.

    Attributes
    ----------
    candidate_id : str
        Unique candidate identifier.

    integrity_score : float
        Final integrity score (0-100).

    profile_verified_score : float
        Profile validation score.

    identity_verified_score : float
        Identity verification score.

    resume_consistency_score : float
        Resume consistency score.

    assessment_integrity_score : float
        Assessment integrity score.

    activity_trust_score : float
        Candidate trustworthiness score.

    anomaly_score : float
        Inverted anomaly score
        (100 - anomaly_risk).
    """

    candidate_id: str
    integrity_score: float
    profile_verified_score: float
    identity_verified_score: float
    resume_consistency_score: float
    assessment_integrity_score: float
    activity_trust_score: float
    anomaly_score: float


# ---------------------------------------------------------------------
# Integrity Scorer
# ---------------------------------------------------------------------


class IntegrityScorer:
    """
    Recruiter-focused integrity scoring engine.

    Evaluates:

    - Profile Validation
    - Identity Verification
    - Resume Consistency
    - Assessment Integrity
    - Activity Trust
    - Anomaly Risk
    """

    def score_candidate(
        self,
        candidate: CandidateProfile,
    ) -> IntegrityScoreResult:
        """
        Score a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        IntegrityScoreResult
        """

        try:
            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            signals = (
                self._get_integrity_signals(
                    candidate
                )
            )

            profile_verified = (
                self._get_signal(
                    signals,
                    "profile_verified",
                )
            )

            identity_verified = (
                self._get_signal(
                    signals,
                    "identity_verified",
                )
            )

            resume_consistency = (
                self._get_signal(
                    signals,
                    "resume_consistency",
                )
            )

            assessment_integrity = (
                self._get_signal(
                    signals,
                    "assessment_integrity",
                )
            )

            activity_trust = (
                self._get_signal(
                    signals,
                    "activity_trust_score",
                )
            )

            anomaly_risk = (
                self._get_signal(
                    signals,
                    "anomaly_risk",
                )
            )

            anomaly_component = (
                100.0 - anomaly_risk
            )

            final_score = (
                profile_verified
                * PROFILE_VERIFIED_WEIGHT
                + identity_verified
                * IDENTITY_VERIFIED_WEIGHT
                + resume_consistency
                * RESUME_CONSISTENCY_WEIGHT
                + assessment_integrity
                * ASSESSMENT_INTEGRITY_WEIGHT
                + activity_trust
                * ACTIVITY_TRUST_WEIGHT
                + anomaly_component
                * ANOMALY_WEIGHT
            )

            final_score = float(
                np.clip(
                    final_score,
                    0.0,
                    100.0,
                )
            )

            return IntegrityScoreResult(
                candidate_id=candidate_id,
                integrity_score=round(
                    final_score,
                    2,
                ),
                profile_verified_score=round(
                    profile_verified,
                    2,
                ),
                identity_verified_score=round(
                    identity_verified,
                    2,
                ),
                resume_consistency_score=round(
                    resume_consistency,
                    2,
                ),
                assessment_integrity_score=round(
                    assessment_integrity,
                    2,
                ),
                activity_trust_score=round(
                    activity_trust,
                    2,
                ),
                anomaly_score=round(
                    anomaly_component,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Integrity scoring failed."
            )

            raise RuntimeError(
                "Failed to score candidate."
            ) from exc

    def score_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[IntegrityScoreResult]:
        """
        Score multiple candidates.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        Returns
        -------
        List[IntegrityScoreResult]
        """

        logger.info(
            "Scoring %s candidates.",
            len(candidates),
        )

        return [
            self.score_candidate(
                candidate
            )
            for candidate in candidates
        ]

    def rank_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[IntegrityScoreResult]:
        """
        Rank candidates by integrity score.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        Returns
        -------
        List[IntegrityScoreResult]
        """

        results = self.score_candidates(
            candidates
        )

        return sorted(
            results,
            key=lambda result:
            result.integrity_score,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            IntegrityScoreResult
        ],
    ) -> Dict[str, float]:
        """
        Compute integrity score statistics.

        Parameters
        ----------
        results : List[IntegrityScoreResult]

        Returns
        -------
        Dict[str, float]
        """

        if not results:
            return {
                "mean_score": 0.0,
                "median_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "std_score": 0.0,
            }

        scores = [
            result.integrity_score
            for result in results
        ]

        return {
            "mean_score":
                round(mean(scores), 2),
            "median_score":
                round(median(scores), 2),
            "max_score":
                round(max(scores), 2),
            "min_score":
                round(min(scores), 2),
            "std_score":
                round(
                    float(
                        np.std(scores)
                    ),
                    2,
                ),
        }

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _get_candidate_id(
        candidate: CandidateProfile,
    ) -> str:
        """
        Extract candidate ID safely.
        """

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

    @staticmethod
    def _get_integrity_signals(
        candidate: CandidateProfile,
    ) -> Dict[str, Any]:
        """
        Extract integrity signals safely.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return candidate.get(
                "integrity_signals",
                {},
            )

        return getattr(
            candidate,
            "integrity_signals",
            {},
        )

    @staticmethod
    def _clip_score(
        value: Any,
    ) -> float:
        """
        Clip values to range 0-100.

        Invalid values fallback to
        DEFAULT_SIGNAL_VALUE.
        """

        try:
            score = float(value)
        except (
            TypeError,
            ValueError,
        ):
            score = DEFAULT_SIGNAL_VALUE

        return float(
            np.clip(
                score,
                0.0,
                100.0,
            )
        )

    def _get_signal(
        self,
        signals: Dict[str, Any],
        key: str,
    ) -> float:
        """
        Safely retrieve signal value.

        Missing values default to 50.
        """

        value = signals.get(
            key,
            DEFAULT_SIGNAL_VALUE,
        )

        return self._clip_score(
            value
        )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        {
            "candidate_id": "C001",
            "integrity_signals": {
                "profile_verified": 100,
                "identity_verified": 100,
                "resume_consistency": 90,
                "assessment_integrity": 95,
                "activity_trust_score": 88,
                "anomaly_risk": 10,
            },
        },
        {
            "candidate_id": "C002",
            "integrity_signals": {
                "profile_verified": 80,
                "identity_verified": 75,
                "resume_consistency": 85,
                "assessment_integrity": 78,
                "activity_trust_score": 70,
                "anomaly_risk": 25,
            },
        },
        {
            "candidate_id": "C003",
            # Missing signals
        },
        {
            "candidate_id": "C004",
            "integrity_signals": {
                "profile_verified": 150,
                "identity_verified": -20,
                "resume_consistency": 120,
                "assessment_integrity": "invalid",
                "activity_trust_score": 95,
                "anomaly_risk": 130,
            },
        },
    ]

    scorer = IntegrityScorer()

    print(
        "\n=== INTEGRITY SCORES ===\n"
    )

    scored_results = (
        scorer.score_candidates(
            candidates
        )
    )

    for result in scored_results:
        print(result)

    print(
        "\n=== RANKED CANDIDATES ===\n"
    )

    ranked_results = (
        scorer.rank_candidates(
            candidates
        )
    )

    for rank, result in enumerate(
        ranked_results,
        start=1,
    ):
        print(
            f"{rank}. "
            f"{result.candidate_id} "
            f"| Integrity Score: "
            f"{result.integrity_score}"
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        scorer.get_statistics(
            ranked_results
        )
    )
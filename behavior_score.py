"""
behavior_score.py

Production-quality behavior scoring module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Evaluates candidate behavioral and engagement signals
to estimate responsiveness, reliability, engagement,
and hiring readiness.

Question Answered
-----------------
"How likely is this candidate to be responsive,
engaged, serious, and reliable during hiring?"

Output
------
Behavior Score (0-100)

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

PROFILE_WEIGHT = 0.20
ASSESSMENT_WEIGHT = 0.20
RESPONSE_WEIGHT = 0.20
CONSISTENCY_WEIGHT = 0.15
ENGAGEMENT_WEIGHT = 0.15
COMMUNICATION_WEIGHT = 0.10

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class BehaviorScoreResult:
    """
    Behavior scoring result.

    Attributes
    ----------
    candidate_id : str
        Unique candidate identifier.

    behavior_score : float
        Final behavior score (0-100).

    profile_score : float
        Profile completeness score.

    assessment_score : float
        Assessment completion score.

    response_score : float
        Response reliability score.

    consistency_score : float
        Application consistency score.

    engagement_score : float
        Engagement and participation score.

    communication_score : float
        Communication quality score.
    """

    candidate_id: str
    behavior_score: float
    profile_score: float
    assessment_score: float
    response_score: float
    consistency_score: float
    engagement_score: float
    communication_score: float


# ---------------------------------------------------------------------
# Behavior Scorer
# ---------------------------------------------------------------------


class BehaviorScorer:
    """
    Recruiter-focused behavior scoring engine.

    Evaluates:

    - Profile Completeness
    - Assessment Completion
    - Response Reliability
    - Application Consistency
    - Engagement
    - Communication Quality
    """

    def score_candidate(
        self,
        candidate: CandidateProfile,
    ) -> BehaviorScoreResult:
        """
        Score a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        BehaviorScoreResult
        """

        try:
            candidate_id = self._get_candidate_id(
                candidate
            )

            signals = self._get_behavioral_signals(
                candidate
            )

            profile_score = self._get_signal(
                signals,
                "profile_completion",
            )

            assessment_score = self._get_signal(
                signals,
                "assessment_completion",
            )

            response_score = self._get_signal(
                signals,
                "response_rate",
            )

            consistency_score = self._get_signal(
                signals,
                "application_consistency",
            )

            engagement_score = self._get_signal(
                signals,
                "engagement_score",
            )

            communication_score = self._get_signal(
                signals,
                "communication_score",
            )

            final_score = (
                profile_score * PROFILE_WEIGHT
                + assessment_score * ASSESSMENT_WEIGHT
                + response_score * RESPONSE_WEIGHT
                + consistency_score * CONSISTENCY_WEIGHT
                + engagement_score * ENGAGEMENT_WEIGHT
                + communication_score
                * COMMUNICATION_WEIGHT
            )

            return BehaviorScoreResult(
                candidate_id=candidate_id,
                behavior_score=round(
                    final_score,
                    2,
                ),
                profile_score=round(
                    profile_score,
                    2,
                ),
                assessment_score=round(
                    assessment_score,
                    2,
                ),
                response_score=round(
                    response_score,
                    2,
                ),
                consistency_score=round(
                    consistency_score,
                    2,
                ),
                engagement_score=round(
                    engagement_score,
                    2,
                ),
                communication_score=round(
                    communication_score,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Behavior scoring failed."
            )

            raise RuntimeError(
                "Failed to score candidate."
            ) from exc

    def score_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[BehaviorScoreResult]:
        """
        Score multiple candidates.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        Returns
        -------
        List[BehaviorScoreResult]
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
    ) -> List[BehaviorScoreResult]:
        """
        Rank candidates by behavior score.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        Returns
        -------
        List[BehaviorScoreResult]
        """

        results = self.score_candidates(
            candidates
        )

        return sorted(
            results,
            key=lambda result:
            result.behavior_score,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            BehaviorScoreResult
        ],
    ) -> Dict[str, float]:
        """
        Compute score statistics.

        Parameters
        ----------
        results : List[BehaviorScoreResult]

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
            result.behavior_score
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
    def _get_behavioral_signals(
        candidate: CandidateProfile,
    ) -> Dict[str, Any]:
        """
        Extract behavioral signals safely.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return candidate.get(
                "behavioral_signals",
                {},
            )

        return getattr(
            candidate,
            "behavioral_signals",
            {},
        )

    @staticmethod
    def _clip_score(
        value: Any,
    ) -> float:
        """
        Clip score to range 0-100.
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
        Retrieve signal with validation.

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
            "behavioral_signals": {
                "profile_completion": 95,
                "assessment_completion": 100,
                "response_rate": 90,
                "application_consistency": 85,
                "engagement_score": 88,
                "communication_score": 92,
            },
        },
        {
            "candidate_id": "C002",
            "behavioral_signals": {
                "profile_completion": 70,
                "assessment_completion": 80,
                "response_rate": 65,
                "application_consistency": 75,
                "engagement_score": 60,
                "communication_score": 68,
            },
        },
        {
            "candidate_id": "C003",
            # Missing signals intentionally
        },
        {
            "candidate_id": "C004",
            "behavioral_signals": {
                "profile_completion": 120,
                "assessment_completion": -10,
                "response_rate": 95,
                "application_consistency": 85,
                "engagement_score": 90,
                "communication_score": 88,
            },
        },
    ]

    scorer = BehaviorScorer()

    print(
        "\n=== BEHAVIOR SCORES ===\n"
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
            f"| Score: "
            f"{result.behavior_score}"
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        scorer.get_statistics(
            ranked_results
        )
    )

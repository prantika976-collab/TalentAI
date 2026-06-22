"""
anomaly_checker.py

Production-quality anomaly detection module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Detect suspicious candidate profiles, unusual patterns,
potential fraud indicators, and profile inconsistencies.

This module generates anomaly-related signals consumed
by integrity_score.py.

Question Answered
-----------------
"How suspicious is this candidate profile?"

Output
------
anomaly_risk (0-100)

0   = No anomaly detected
100 = Extremely suspicious profile

"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List, Set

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
# Risk Weights
# ---------------------------------------------------------------------

EXPERIENCE_WEIGHT = 0.25
SKILL_WEIGHT = 0.20
PROFILE_WEIGHT = 0.20
ACTIVITY_WEIGHT = 0.15
VERIFICATION_WEIGHT = 0.20

# ---------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------

MAX_REASONABLE_EXPERIENCE_YEARS = 50
MAX_REASONABLE_SKILLS = 100
MAX_REASONABLE_ENDORSEMENTS = 10000
KEYWORD_STUFFING_THRESHOLD = 8
REPEATED_CONTENT_THRESHOLD = 0.35

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class AnomalyCheckResult:
    """
    Candidate anomaly assessment result.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    anomaly_risk : float
        Overall anomaly risk.

    experience_risk : float
        Experience anomaly risk.

    skill_risk : float
        Skill anomaly risk.

    profile_risk : float
        Profile anomaly risk.

    activity_risk : float
        Activity anomaly risk.

    verification_risk : float
        Verification anomaly risk.
    """

    candidate_id: str
    anomaly_risk: float
    experience_risk: float
    skill_risk: float
    profile_risk: float
    activity_risk: float
    verification_risk: float


# ---------------------------------------------------------------------
# Anomaly Checker
# ---------------------------------------------------------------------


class AnomalyChecker:
    """
    Detect candidate anomalies and fraud indicators.

    Categories
    ----------
    - Experience Anomalies
    - Skill Anomalies
    - Profile Anomalies
    - Activity Anomalies
    - Verification Anomalies
    """

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def check_candidate(
        self,
        candidate: CandidateProfile,
    ) -> AnomalyCheckResult:
        """
        Check a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        AnomalyCheckResult
        """

        try:
            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            experience_risk = (
                self._evaluate_experience_risk(
                    candidate
                )
            )

            skill_risk = (
                self._evaluate_skill_risk(
                    candidate
                )
            )

            profile_risk = (
                self._evaluate_profile_risk(
                    candidate
                )
            )

            activity_risk = (
                self._evaluate_activity_risk(
                    candidate
                )
            )

            verification_risk = (
                self._evaluate_verification_risk(
                    candidate
                )
            )

            anomaly_risk = (
                experience_risk
                * EXPERIENCE_WEIGHT
                + skill_risk
                * SKILL_WEIGHT
                + profile_risk
                * PROFILE_WEIGHT
                + activity_risk
                * ACTIVITY_WEIGHT
                + verification_risk
                * VERIFICATION_WEIGHT
            )

            anomaly_risk = self._clip_score(
                anomaly_risk
            )

            return AnomalyCheckResult(
                candidate_id=candidate_id,
                anomaly_risk=round(
                    anomaly_risk,
                    2,
                ),
                experience_risk=round(
                    experience_risk,
                    2,
                ),
                skill_risk=round(
                    skill_risk,
                    2,
                ),
                profile_risk=round(
                    profile_risk,
                    2,
                ),
                activity_risk=round(
                    activity_risk,
                    2,
                ),
                verification_risk=round(
                    verification_risk,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Anomaly check failed."
            )

            raise RuntimeError(
                "Failed to analyze candidate."
            ) from exc

    def check_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[
        AnomalyCheckResult
    ]:
        """
        Check multiple candidates.
        """

        logger.info(
            "Checking anomalies for %s candidates.",
            len(candidates),
        )

        return [
            self.check_candidate(
                candidate
            )
            for candidate in candidates
        ]

    def rank_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[
        AnomalyCheckResult
    ]:
        """
        Rank candidates by anomaly risk.

        Higher anomaly risk appears first.
        """

        results = (
            self.check_candidates(
                candidates
            )
        )

        return sorted(
            results,
            key=lambda result:
            result.anomaly_risk,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            AnomalyCheckResult
        ],
    ) -> Dict[str, float]:
        """
        Generate anomaly statistics.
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
            result.anomaly_risk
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
    # Experience Risk
    # -----------------------------------------------------------------

    def _evaluate_experience_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect experience anomalies.
        """

        risk = 0.0

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        history = self._get_field(
            candidate,
            "career_history",
            [],
        )

        years = float(
            profile.get(
                "years_of_experience",
                0,
            )
            or 0
        )

        if years > (
            MAX_REASONABLE_EXPERIENCE_YEARS
        ):
            risk += 40

        for job in history:

            duration = float(
                job.get(
                    "duration_months",
                    0,
                )
                or 0
            )

            if duration < 0:
                risk += 50

            if duration > 600:
                risk += 20

        total_months = sum(
            max(
                float(
                    job.get(
                        "duration_months",
                        0,
                    )
                    or 0
                ),
                0,
            )
            for job in history
        )

        if (
            years > 0
            and abs(
                years
                - (
                    total_months
                    / 12
                )
            )
            > 10
        ):
            risk += 30

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Skill Risk
    # -----------------------------------------------------------------

    def _evaluate_skill_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect skill inflation indicators.
        """

        risk = 0.0

        skills = self._get_field(
            candidate,
            "skills",
            [],
        )

        if (
            len(skills)
            > MAX_REASONABLE_SKILLS
        ):
            risk += 35

        seen: Set[str] = set()

        duplicate_count = 0

        for skill in skills:

            skill_name = (
                str(
                    skill.get(
                        "name",
                        "",
                    )
                )
                .strip()
                .lower()
            )

            if not skill_name:
                continue

            if skill_name in seen:
                duplicate_count += 1

            seen.add(
                skill_name
            )

            endorsements = float(
                skill.get(
                    "endorsements",
                    0,
                )
                or 0
            )

            if (
                endorsements
                > MAX_REASONABLE_ENDORSEMENTS
            ):
                risk += 10

        risk += min(
            duplicate_count * 5,
            40,
        )

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Profile Risk
    # -----------------------------------------------------------------

    def _evaluate_profile_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect profile anomalies.
        """

        risk = 0.0

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        summary = str(
            profile.get(
                "summary",
                "",
            )
            or ""
        )

        if not summary.strip():
            risk += 30

        risk += (
            self._keyword_stuffing_risk(
                summary
            )
        )

        risk += (
            self._repeated_content_risk(
                summary
            )
        )

        missing_sections = 0

        if not profile:
            missing_sections += 1

        if not self._get_field(
            candidate,
            "skills",
            [],
        ):
            missing_sections += 1

        if not self._get_field(
            candidate,
            "career_history",
            [],
        ):
            missing_sections += 1

        risk += (
            missing_sections * 15
        )

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Activity Risk
    # -----------------------------------------------------------------

    def _evaluate_activity_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect suspicious activity metrics.
        """

        signals = self._get_field(
            candidate,
            "behavioral_signals",
            {},
        )

        risk = 0.0

        response_rate = float(
            signals.get(
                "response_rate",
                50,
            )
            or 50
        )

        engagement_score = float(
            signals.get(
                "engagement_score",
                50,
            )
            or 50
        )

        assessment_completion = float(
            signals.get(
                "assessment_completion",
                50,
            )
            or 50
        )

        if (
            response_rate == 100
            and engagement_score < 10
        ):
            risk += 30

        if (
            engagement_score == 100
            and response_rate < 10
        ):
            risk += 30

        if (
            assessment_completion == 100
            and engagement_score < 5
        ):
            risk += 20

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Verification Risk
    # -----------------------------------------------------------------

    def _evaluate_verification_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect verification anomalies.
        """

        verification = (
            self._get_field(
                candidate,
                "verification",
                {},
            )
        )

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        risk = 0.0

        years = float(
            profile.get(
                "years_of_experience",
                0,
            )
            or 0
        )

        verified_count = sum(
            [
                bool(
                    verification.get(
                        "verified_email",
                        False,
                    )
                ),
                bool(
                    verification.get(
                        "verified_phone",
                        False,
                    )
                ),
                bool(
                    verification.get(
                        "verified_linkedin",
                        False,
                    )
                ),
                bool(
                    verification.get(
                        "government_id_verified",
                        False,
                    )
                ),
            ]
        )

        if (
            years >= 15
            and verified_count == 0
        ):
            risk += 50

        if (
            years >= 10
            and not verification.get(
                "verified_linkedin",
                False,
            )
        ):
            risk += 20

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Content Analysis
    # -----------------------------------------------------------------

    def _keyword_stuffing_risk(
        self,
        text: str,
    ) -> float:
        """
        Detect excessive repetition.
        """

        words = re.findall(
            r"\b\w+\b",
            text.lower(),
        )

        if not words:
            return 0.0

        counts: Dict[
            str,
            int
        ] = {}

        for word in words:
            counts[word] = (
                counts.get(
                    word,
                    0,
                )
                + 1
            )

        max_frequency = max(
            counts.values()
        )

        if (
            max_frequency
            >= KEYWORD_STUFFING_THRESHOLD
        ):
            return 30.0

        return 0.0

    def _repeated_content_risk(
        self,
        text: str,
    ) -> float:
        """
        Detect repeated content.
        """

        words = re.findall(
            r"\b\w+\b",
            text.lower(),
        )

        if len(words) < 10:
            return 0.0

        unique_ratio = (
            len(set(words))
            / len(words)
        )

        if (
            unique_ratio
            < REPEATED_CONTENT_THRESHOLD
        ):
            return 20.0

        return 0.0

    # -----------------------------------------------------------------
    # Helpers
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
    def _get_field(
        source: Any,
        field: str,
        default: Any,
    ) -> Any:
        """
        Safe field extraction.
        """

        if isinstance(
            source,
            dict,
        ):
            return source.get(
                field,
                default,
            )

        return getattr(
            source,
            field,
            default,
        )

    @staticmethod
    def _clip_score(
        value: Any,
    ) -> float:
        """
        Clip score to range 0-100.
        """

        try:
            value = float(
                value
            )
        except (
            TypeError,
            ValueError,
        ):
            value = 0.0

        return float(
            np.clip(
                value,
                0.0,
                100.0,
            )
        )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        {
            "candidate_id": "C001",
            "profile": {
                "summary":
                    "Experienced Python backend engineer.",
                "years_of_experience":
                    8,
            },
            "skills": [
                {
                    "name":
                        "Python",
                    "endorsements":
                        100,
                }
            ],
            "career_history": [
                {
                    "duration_months":
                        96,
                }
            ],
            "verification": {
                "verified_email":
                    True,
                "verified_phone":
                    True,
                "verified_linkedin":
                    True,
            },
        },
        {
            "candidate_id": "C002",
            "profile": {
                "summary":
                    (
                        "python python python "
                        "python python python "
                        "python python python"
                    ),
                "years_of_experience":
                    75,
            },
            "skills": (
                [
                    {
                        "name":
                            "Python",
                        "endorsements":
                            25000,
                    }
                ]
                * 15
            ),
            "career_history": [
                {
                    "duration_months":
                        -24,
                }
            ],
            "verification": {},
        },
        {
            "candidate_id": "C003",
        },
    ]

    checker = (
        AnomalyChecker()
    )

    results = (
        checker.rank_candidates(
            candidates
        )
    )

    print(
        "\n=== ANOMALY RESULTS ===\n"
    )

    for result in results:
        print(result)

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        checker.get_statistics(
            results
        )
    )
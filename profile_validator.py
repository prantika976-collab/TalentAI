"""
profile_validator.py

Production-quality profile validation module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Validate candidate profile authenticity,
completeness, and consistency.

This module generates integrity-related signals
consumed by integrity_score.py.

Evaluates:

1. Profile Verification
2. Identity Verification
3. Resume Consistency

Output
------
Scores normalized to range 0-100.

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

PROFILE_WEIGHT = 0.40
IDENTITY_WEIGHT = 0.30
CONSISTENCY_WEIGHT = 0.30

MAX_OVERLAP_MONTHS = 6

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class ProfileValidationResult:
    """
    Profile validation result.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    profile_verified_score : float
        Profile completeness and verification score.

    identity_verified_score : float
        Identity verification score.

    resume_consistency_score : float
        Resume consistency score.

    overall_validation_score : float
        Combined validation score.
    """

    candidate_id: str
    profile_verified_score: float
    identity_verified_score: float
    resume_consistency_score: float
    overall_validation_score: float


# ---------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------


class ProfileValidator:
    """
    Candidate profile validation engine.

    Evaluates:

    - Profile Verification
    - Identity Verification
    - Resume Consistency
    """

    # -------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------

    def validate_candidate(
        self,
        candidate: CandidateProfile,
    ) -> ProfileValidationResult:
        """
        Validate a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        ProfileValidationResult
        """

        try:
            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            profile_score = (
                self._evaluate_profile_verification(
                    candidate
                )
            )

            identity_score = (
                self._evaluate_identity_verification(
                    candidate
                )
            )

            consistency_score = (
                self._evaluate_resume_consistency(
                    candidate
                )
            )

            overall_score = (
                profile_score
                * PROFILE_WEIGHT
                + identity_score
                * IDENTITY_WEIGHT
                + consistency_score
                * CONSISTENCY_WEIGHT
            )

            overall_score = self._clip_score(
                overall_score
            )

            return ProfileValidationResult(
                candidate_id=candidate_id,
                profile_verified_score=round(
                    profile_score,
                    2,
                ),
                identity_verified_score=round(
                    identity_score,
                    2,
                ),
                resume_consistency_score=round(
                    consistency_score,
                    2,
                ),
                overall_validation_score=round(
                    overall_score,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Profile validation failed."
            )

            raise RuntimeError(
                "Failed to validate candidate."
            ) from exc

    def validate_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[
        ProfileValidationResult
    ]:
        """
        Validate multiple candidates.
        """

        logger.info(
            "Validating %s candidates.",
            len(candidates),
        )

        return [
            self.validate_candidate(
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
        ProfileValidationResult
    ]:
        """
        Rank candidates by validation score.
        """

        results = (
            self.validate_candidates(
                candidates
            )
        )

        return sorted(
            results,
            key=lambda result:
            result.overall_validation_score,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            ProfileValidationResult
        ],
    ) -> Dict[str, float]:
        """
        Compute validation statistics.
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
            result.overall_validation_score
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

    # -------------------------------------------------------------
    # Profile Verification
    # -------------------------------------------------------------

    def _evaluate_profile_verification(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Evaluate profile completeness.
        """

        score = 0.0
        total_checks = 5

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        if profile:
            score += 1

        if self._has_required_profile_fields(
            profile
        ):
            score += 1

        if self._has_contact_information(
            candidate
        ):
            score += 1

        if self._has_work_history(
            candidate
        ):
            score += 1

        if self._has_skills(
            candidate
        ):
            score += 1

        return (
            score / total_checks
        ) * 100.0

    # -------------------------------------------------------------
    # Identity Verification
    # -------------------------------------------------------------

    def _evaluate_identity_verification(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Evaluate identity verification.
        """

        score = 0.0
        total_checks = 5

        signals = self._get_field(
            candidate,
            "verification",
            {},
        )

        if signals.get(
            "verified_email",
            False,
        ):
            score += 1

        if signals.get(
            "verified_phone",
            False,
        ):
            score += 1

        if signals.get(
            "verified_linkedin",
            False,
        ):
            score += 1

        if signals.get(
            "government_id_verified",
            False,
        ):
            score += 1

        if self._has_professional_links(
            candidate
        ):
            score += 1

        return (
            score / total_checks
        ) * 100.0

    # -------------------------------------------------------------
    # Resume Consistency
    # -------------------------------------------------------------

    def _evaluate_resume_consistency(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Evaluate profile consistency.
        """

        score = 100.0

        history = self._get_field(
            candidate,
            "career_history",
            [],
        )

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        if not history:
            return 50.0

        score -= (
            self._check_experience_mismatch(
                profile,
                history,
            )
        )

        score -= (
            self._check_title_mismatch(
                profile,
                history,
            )
        )

        score -= (
            self._check_impossible_timelines(
                history
            )
        )

        score -= (
            self._check_excessive_overlap(
                history
            )
        )

        return self._clip_score(
            score
        )

    # -------------------------------------------------------------
    # Consistency Checks
    # -------------------------------------------------------------

    def _check_experience_mismatch(
        self,
        profile: Dict[str, Any],
        history: List[
            Dict[str, Any]
        ],
    ) -> float:
        """
        Compare profile experience vs history.
        """

        years = float(
            profile.get(
                "years_of_experience",
                0,
            )
            or 0
        )

        history_months = sum(
            float(
                job.get(
                    "duration_months",
                    0,
                )
                or 0
            )
            for job in history
        )

        history_years = (
            history_months / 12
        )

        difference = abs(
            years - history_years
        )

        if difference <= 1:
            return 0

        if difference <= 2:
            return 10

        return 20

    def _check_title_mismatch(
        self,
        profile: Dict[str, Any],
        history: List[
            Dict[str, Any]
        ],
    ) -> float:
        """
        Compare current title with latest role.
        """

        current_title = str(
            profile.get(
                "current_title",
                "",
            )
        ).strip().lower()

        latest_job = history[-1]

        latest_title = str(
            latest_job.get(
                "title",
                "",
            )
        ).strip().lower()

        if (
            current_title
            and latest_title
            and current_title
            != latest_title
        ):
            return 15

        return 0

    def _check_impossible_timelines(
        self,
        history: List[
            Dict[str, Any]
        ],
    ) -> float:
        """
        Penalize invalid durations.
        """

        for job in history:

            duration = float(
                job.get(
                    "duration_months",
                    0,
                )
                or 0
            )

            if duration < 0:
                return 25

        return 0

    def _check_excessive_overlap(
        self,
        history: List[
            Dict[str, Any]
        ],
    ) -> float:
        """
        Placeholder overlap detector.

        Uses optional overlap_months
        field if available.
        """

        overlap_penalty = 0

        for job in history:

            overlap = float(
                job.get(
                    "overlap_months",
                    0,
                )
                or 0
            )

            if (
                overlap
                > MAX_OVERLAP_MONTHS
            ):
                overlap_penalty += 10

        return min(
            overlap_penalty,
            20,
        )

    # -------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------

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
            value = float(value)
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

    def _has_required_profile_fields(
        self,
        profile: Dict[str, Any],
    ) -> bool:
        """
        Check required profile fields.
        """

        required = [
            "headline",
            "summary",
            "current_title",
        ]

        return all(
            profile.get(field)
            for field in required
        )

    def _has_contact_information(
        self,
        candidate: CandidateProfile,
    ) -> bool:
        """
        Check contact info presence.
        """

        contact = self._get_field(
            candidate,
            "contact",
            {},
        )

        return bool(
            contact.get("email")
            or contact.get("phone")
        )

    def _has_work_history(
        self,
        candidate: CandidateProfile,
    ) -> bool:
        """
        Check work history.
        """

        history = self._get_field(
            candidate,
            "career_history",
            [],
        )

        return len(history) > 0

    def _has_skills(
        self,
        candidate: CandidateProfile,
    ) -> bool:
        """
        Check skills section.
        """

        skills = self._get_field(
            candidate,
            "skills",
            [],
        )

        return len(skills) > 0

    def _has_professional_links(
        self,
        candidate: CandidateProfile,
    ) -> bool:
        """
        Check LinkedIn, GitHub, portfolio.
        """

        links = self._get_field(
            candidate,
            "links",
            {},
        )

        return any(
            links.get(key)
            for key in (
                "linkedin",
                "github",
                "portfolio",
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
                "headline":
                    "Senior Backend Engineer",
                "summary":
                    "Experienced Python engineer",
                "current_title":
                    "Senior Backend Engineer",
                "years_of_experience":
                    8,
            },
            "contact": {
                "email":
                    "candidate@email.com",
                "phone":
                    "+91-9999999999",
            },
            "verification": {
                "verified_email": True,
                "verified_phone": True,
                "verified_linkedin": True,
                "government_id_verified": True,
            },
            "links": {
                "linkedin":
                    "linkedin.com/in/test",
                "github":
                    "github.com/test",
            },
            "career_history": [
                {
                    "title":
                        "Senior Backend Engineer",
                    "duration_months":
                        96,
                }
            ],
            "skills": [
                {"name": "Python"}
            ],
        },
        {
            "candidate_id": "C002",
            "profile": {},
            "career_history": [],
            "skills": [],
        },
        {
            "candidate_id": "C003",
            "profile": {
                "current_title":
                    "Manager",
                "years_of_experience":
                    5,
            },
            "career_history": [
                {
                    "title":
                        "Engineer",
                    "duration_months":
                        -5,
                }
            ],
        },
    ]

    validator = (
        ProfileValidator()
    )

    results = (
        validator.rank_candidates(
            candidates
        )
    )

    print(
        "\n=== PROFILE VALIDATION RESULTS ===\n"
    )

    for result in results:
        print(result)

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        validator.get_statistics(
            results
        )
    )
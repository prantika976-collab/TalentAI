"""
honeypot_detector.py

Production-quality honeypot detection module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Detect candidates that trigger recruiter-defined honeypot
rules, fraud traps, synthetic-profile indicators, and
suspicious application behavior.

This module generates structured signals that can be
consumed by:

- integrity_score.py
- ranking pipelines
- recruiter review systems

Question Answered
-----------------
"How likely is this candidate profile to be synthetic,
fraudulent, manipulated, or intentionally optimized to
game ranking systems?"

Output
------
honeypot_risk (0-100)

0   = No suspicious signals detected
100 = Extremely suspicious profile

"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List
from urllib.parse import urlparse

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

EMAIL_WEIGHT = 0.20
LINK_WEIGHT = 0.20
KEYWORD_WEIGHT = 0.20
EXPERIENCE_WEIGHT = 0.20
ACTIVITY_WEIGHT = 0.20

# ---------------------------------------------------------------------
# Detection Constants
# ---------------------------------------------------------------------

DISPOSABLE_EMAIL_DOMAINS = {
    "mailinator.com",
    "guerrillamail.com",
    "10minutemail.com",
    "tempmail.com",
    "tempmail.com",
    "yopmail.com",
    "sharklasers.com",
    "throwawaymail.com",
}

SUSPICIOUS_KEYWORDS = {
    "best",
    "world-class",
    "top 1%",
    "guaranteed",
    "genius",
    "unmatched",
    "rockstar",
    "ninja",
    "guru",
    "elite",
}

KEYWORD_REPEAT_THRESHOLD = 8
MAX_REASONABLE_EXPERIENCE = 50

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class HoneypotResult:
    """
    Honeypot detection result.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    honeypot_risk : float
        Final weighted risk score.

    suspicious_email_score : float
        Email-related suspicion score.

    suspicious_link_score : float
        Link-related suspicion score.

    suspicious_keyword_score : float
        Resume keyword trap score.

    suspicious_experience_score : float
        Experience-related suspicion score.

    suspicious_activity_score : float
        Activity pattern suspicion score.
    """

    candidate_id: str
    honeypot_risk: float
    suspicious_email_score: float
    suspicious_link_score: float
    suspicious_keyword_score: float
    suspicious_experience_score: float
    suspicious_activity_score: float


# ---------------------------------------------------------------------
# Honeypot Detector
# ---------------------------------------------------------------------


class HoneypotDetector:
    """
    Recruiter-facing honeypot detection engine.

    Detects:

    - Suspicious emails
    - Suspicious professional links
    - Keyword stuffing
    - Experience manipulation
    - Artificial engagement patterns
    """

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def check_candidate(
        self,
        candidate: CandidateProfile,
    ) -> HoneypotResult:
        """
        Analyze a candidate profile.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        HoneypotResult
        """

        try:
            candidate_id = self._get_candidate_id(
                candidate
            )

            email_score = (
                self._evaluate_email_risk(
                    candidate
                )
            )

            link_score = (
                self._evaluate_link_risk(
                    candidate
                )
            )

            keyword_score = (
                self._evaluate_keyword_risk(
                    candidate
                )
            )

            experience_score = (
                self._evaluate_experience_risk(
                    candidate
                )
            )

            activity_score = (
                self._evaluate_activity_risk(
                    candidate
                )
            )

            final_risk = (
                email_score * EMAIL_WEIGHT
                + link_score * LINK_WEIGHT
                + keyword_score * KEYWORD_WEIGHT
                + experience_score * EXPERIENCE_WEIGHT
                + activity_score * ACTIVITY_WEIGHT
            )

            final_risk = self._clip_score(
                final_risk
            )

            return HoneypotResult(
                candidate_id=candidate_id,
                honeypot_risk=round(
                    final_risk,
                    2,
                ),
                suspicious_email_score=round(
                    email_score,
                    2,
                ),
                suspicious_link_score=round(
                    link_score,
                    2,
                ),
                suspicious_keyword_score=round(
                    keyword_score,
                    2,
                ),
                suspicious_experience_score=round(
                    experience_score,
                    2,
                ),
                suspicious_activity_score=round(
                    activity_score,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Failed to analyze candidate."
            )

            raise RuntimeError(
                "Honeypot detection failed."
            ) from exc

    def check_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[HoneypotResult]:
        """
        Analyze multiple candidates.
        """

        logger.info(
            "Checking honeypot rules for %s candidates.",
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
    ) -> List[HoneypotResult]:
        """
        Rank candidates by risk.

        Higher risk first.
        """

        results = self.check_candidates(
            candidates
        )

        return sorted(
            results,
            key=lambda x: x.honeypot_risk,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            HoneypotResult
        ],
    ) -> Dict[str, float]:
        """
        Generate score statistics.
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
            r.honeypot_risk
            for r in results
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
    # Email Detection
    # -----------------------------------------------------------------

    def _evaluate_email_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect suspicious email usage.
        """

        risk = 0.0

        contact = self._get_field(
            candidate,
            "contact",
            {},
        )

        email = str(
            contact.get(
                "email",
                "",
            )
            or ""
        ).lower()

        if not email:
            return 40.0

        if not self._is_valid_email(
            email
        ):
            risk += 50

        domain = (
            email.split("@")[-1]
            if "@"
            in email
            else ""
        )

        if (
            domain
            in DISPOSABLE_EMAIL_DOMAINS
        ):
            risk += 50

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Link Detection
    # -----------------------------------------------------------------

    def _evaluate_link_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect suspicious professional links.
        """

        risk = 0.0

        links = self._get_field(
            candidate,
            "links",
            {},
        )

        linkedin = str(
            links.get(
                "linkedin",
                "",
            )
            or ""
        )

        github = str(
            links.get(
                "github",
                "",
            )
            or ""
        )

        portfolio = str(
            links.get(
                "portfolio",
                "",
            )
            or ""
        )

        if not linkedin:
            risk += 20

        elif not self._is_valid_url(
            linkedin
        ):
            risk += 40

        elif (
            "linkedin.com"
            not in linkedin.lower()
        ):
            risk += 50

        if github:

            if not self._is_valid_url(
                github
            ):
                risk += 25

            elif (
                "github.com"
                not in github.lower()
            ):
                risk += 40

        if portfolio:

            if not self._is_valid_url(
                portfolio
            ):
                risk += 25

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Keyword Trap Detection
    # -----------------------------------------------------------------

    def _evaluate_keyword_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect keyword stuffing and synthetic text.
        """

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        text = " ".join(
            [
                str(
                    profile.get(
                        "headline",
                        "",
                    )
                ),
                str(
                    profile.get(
                        "summary",
                        "",
                    )
                ),
            ]
        ).lower()

        if not text.strip():
            return 40.0

        risk = 0.0

        for keyword in (
            SUSPICIOUS_KEYWORDS
        ):
            count = text.count(
                keyword
            )

            if count >= 3:
                risk += 10

        words = re.findall(
            r"\b\w+\b",
            text,
        )

        if words:

            max_count = max(
                words.count(word)
                for word in set(words)
            )

            if (
                max_count
                >= KEYWORD_REPEAT_THRESHOLD
            ):
                risk += 40

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Experience Trap Detection
    # -----------------------------------------------------------------

    def _evaluate_experience_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect suspicious experience claims.
        """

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

        risk = 0.0

        if (
            years
            > MAX_REASONABLE_EXPERIENCE
        ):
            risk += 50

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

        history_years = (
            total_months / 12
        )

        if (
            years > 0
            and abs(
                years
                - history_years
            )
            > 10
        ):
            risk += 35

        if (
            years > 20
            and len(history)
            <= 1
        ):
            risk += 25

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Activity Trap Detection
    # -----------------------------------------------------------------

    def _evaluate_activity_risk(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Detect impossible engagement patterns.
        """

        signals = self._get_field(
            candidate,
            "behavioral_signals",
            {},
        )

        engagement = float(
            signals.get(
                "engagement_score",
                50,
            )
            or 50
        )

        assessment = float(
            signals.get(
                "assessment_completion",
                50,
            )
            or 50
        )

        response_rate = float(
            signals.get(
                "response_rate",
                50,
            )
            or 50
        )

        risk = 0.0

        if (
            assessment == 100
            and engagement < 10
        ):
            risk += 40

        if (
            response_rate == 100
            and engagement < 10
        ):
            risk += 30

        if (
            engagement == 100
            and response_rate < 10
        ):
            risk += 30

        return self._clip_score(
            risk
        )

    # -----------------------------------------------------------------
    # Helper Methods
    # -----------------------------------------------------------------

    @staticmethod
    def _is_valid_email(
        email: str,
    ) -> bool:
        """
        Validate email structure.
        """

        pattern = (
            r"^[A-Za-z0-9._%+-]+"
            r"@[A-Za-z0-9.-]+"
            r"\.[A-Za-z]{2,}$"
        )

        return bool(
            re.match(
                pattern,
                email,
            )
        )

    @staticmethod
    def _is_valid_url(
        url: str,
    ) -> bool:
        """
        Validate URL structure.
        """

        try:
            parsed = urlparse(
                url
            )

            return bool(
                parsed.scheme
                and parsed.netloc
            )

        except Exception:
            return False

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
        Clip score into range 0-100.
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
            "contact": {
                "email":
                    "john.smith@gmail.com"
            },
            "links": {
                "linkedin":
                    "https://linkedin.com/in/johnsmith",
                "github":
                    "https://github.com/johnsmith",
            },
            "profile": {
                "headline":
                    "Backend Engineer",
                "summary":
                    "Experienced Python developer.",
                "years_of_experience":
                    7,
            },
            "career_history": [
                {
                    "duration_months":
                        84,
                }
            ],
            "behavioral_signals": {
                "engagement_score":
                    80,
                "assessment_completion":
                    90,
                "response_rate":
                    85,
            },
        },
        {
            "candidate_id": "C002",
            "contact": {
                "email":
                    "candidate@mailinator.com"
            },
            "links": {
                "linkedin":
                    "fake-linkedin-site.com",
                "github":
                    "fake-github-site.com",
            },
            "profile": {
                "headline":
                    "WORLD CLASS ROCKSTAR NINJA",
                "summary":
                    (
                        "best best best best "
                        "best best best best "
                        "elite genius guru"
                    ),
                "years_of_experience":
                    65,
            },
            "career_history": [
                {
                    "duration_months":
                        12,
                    }
            ],
            "behavioral_signals": {
                "engagement_score":
                    0,
                "assessment_completion":
                    100,
                "response_rate":
                    100,
            },
        },
        {
            "candidate_id": "C003",
        },
        {
            "candidate_id": "C004",
            "contact": {
                "email":
                    "fake@@invalid"
            },
            "profile": {
                "headline":
                    "Top 1% Elite Genius",
                "summary":
                    "Top 1% Top 1% Top 1% "
                    "Elite Elite Elite",
                "years_of_experience":
                    80,
            },
            "behavioral_signals": {
                "engagement_score":
                    0,
                "assessment_completion":
                    100,
                "response_rate":
                    100,
            },
        },
    ]

    detector = HoneypotDetector()

    results = detector.rank_candidates(
        candidates
    )

    print(
        "\n=== HONEYPOT DETECTION RESULTS ===\n"
    )

    for result in results:
        print(result)

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        detector.get_statistics(
            results
        )
    )
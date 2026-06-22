"""
experience_score.py

Production-quality experience scoring module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Answers the recruiter question:

    "Does this candidate have the right level and quality
     of experience for this role?"

This module evaluates:

1. Experience Years Match
2. Title Match
3. Career Progression
4. Industry Relevance
5. Company Quality
6. Career Stability

Output
------
Experience Match Score (0-100)

"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from candidate_parser import CandidateProfile
except ImportError:
    CandidateProfile = dict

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
# Constants
# ---------------------------------------------------------------------

TITLE_NORMALIZATION = {
    "swe": "Software Engineer",
    "sde": "Software Engineer",
    "backend developer": "Backend Engineer",
    "backend engineer": "Backend Engineer",
    "software engineer": "Software Engineer",
    "platform engineer": "Platform Engineer",
    "full stack engineer": "Full Stack Engineer",
    "ml engineer": "Machine Learning Engineer",
    "data scientist": "Data Scientist",
}

SENIORITY_LEVELS = {
    "intern": 0,
    "junior": 1,
    "associate": 2,
    "engineer": 3,
    "senior": 4,
    "staff": 5,
    "lead": 6,
    "principal": 7,
    "manager": 8,
    "director": 9,
    "vp": 10,
    "vice president": 10,
    "head": 11,
    "chief": 12,
}

INDUSTRY_KEYWORDS = {
    "fintech": "Fintech",
    "banking": "Fintech",
    "payments": "Fintech",
    "saas": "SaaS",
    "cloud": "Cloud",
    "aws": "Cloud",
    "azure": "Cloud",
    "gcp": "Cloud",
    "software": "Software",
    "it services": "IT Services",
    "consulting": "IT Services",
    "artificial intelligence": "AI/ML",
    "machine learning": "AI/ML",
    "ai": "AI/ML",
    "ml": "AI/ML",
    "healthcare": "Healthcare",
    "ecommerce": "E-Commerce",
}

COMPANY_SIZE_SCORES = {
    "10001+": 100,
    "5001-10000": 90,
    "1001-5000": 80,
    "501-1000": 70,
    "201-500": 60,
    "51-200": 50,
    "11-50": 40,
    "1-10": 30,
}

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class ExperienceScoreResult:
    """
    Experience scoring result.
    """

    candidate_id: str
    experience_score: float
    years_match_score: float
    title_match_score: float
    progression_score: float
    industry_score: float
    company_score: float
    stability_score: float


# ---------------------------------------------------------------------
# Experience Scorer
# ---------------------------------------------------------------------


class ExperienceScorer:
    """
    Recruiter-style experience scoring engine.
    """

    # -------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------

    def score_candidate(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> ExperienceScoreResult:
        """
        Score a single candidate.
        """

        if not job_description.strip():
            raise ValueError(
                "Job description cannot be empty."
            )

        try:
            years_score = (
                self._evaluate_years_match(
                    candidate,
                    job_description,
                )
            )

            title_score = (
                self._evaluate_title_match(
                    candidate,
                    job_description,
                )
            )

            progression_score = (
                self.evaluate_progression(
                    candidate
                )
            )

            industry_score = (
                self._evaluate_industry_relevance(
                    candidate,
                    job_description,
                )
            )

            company_score = (
                self._evaluate_company_quality(
                    candidate
                )
            )

            stability_score = (
                self.evaluate_stability(
                    candidate
                )
            )

            final_score = (
                years_score * 0.30
                + title_score * 0.25
                + progression_score * 0.15
                + industry_score * 0.10
                + company_score * 0.10
                + stability_score * 0.10
            )

            return ExperienceScoreResult(
                candidate_id=self._get_candidate_id(
                    candidate
                ),
                experience_score=round(
                    final_score,
                    2,
                ),
                years_match_score=round(
                    years_score,
                    2,
                ),
                title_match_score=round(
                    title_score,
                    2,
                ),
                progression_score=round(
                    progression_score,
                    2,
                ),
                industry_score=round(
                    industry_score,
                    2,
                ),
                company_score=round(
                    company_score,
                    2,
                ),
                stability_score=round(
                    stability_score,
                    2,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Experience scoring failed."
            )
            raise RuntimeError(
                "Failed to score candidate."
            ) from exc

    def score_candidates(
        self,
        candidates: List[CandidateProfile],
        job_description: str,
    ) -> List[ExperienceScoreResult]:
        """
        Score multiple candidates.
        """

        return [
            self.score_candidate(
                candidate,
                job_description,
            )
            for candidate in candidates
        ]

    def rank_candidates(
        self,
        candidates: List[CandidateProfile],
        job_description: str,
    ) -> List[ExperienceScoreResult]:
        """
        Rank candidates by experience score.
        """

        results = self.score_candidates(
            candidates,
            job_description,
        )

        return sorted(
            results,
            key=lambda x:
            x.experience_score,
            reverse=True,
        )

    # -------------------------------------------------------------
    # Experience Extraction
    # -------------------------------------------------------------

    def extract_required_experience(
        self,
        job_description: str,
    ) -> Optional[float]:
        """
        Extract required years of experience.

        Supports:

        - 5 years
        - 3+ years
        - 7-10 years
        """

        text = job_description.lower()

        range_match = re.search(
            r"(\d+)\s*[-–]\s*(\d+)\s*years",
            text,
        )

        if range_match:
            low = float(
                range_match.group(1)
            )
            high = float(
                range_match.group(2)
            )
            return (low + high) / 2

        plus_match = re.search(
            r"(\d+)\s*\+\s*years",
            text,
        )

        if plus_match:
            return float(
                plus_match.group(1)
            )

        years_match = re.search(
            r"(\d+)\s*years",
            text,
        )

        if years_match:
            return float(
                years_match.group(1)
            )

        return None

    def extract_job_title(
        self,
        job_description: str,
    ) -> str:
        """
        Extract probable job title from JD.
        """

        patterns = [
            r"looking for a\s+(.*?)\s+with",
            r"hiring a\s+(.*?)\s+with",
            r"seeking a\s+(.*?)\s+with",
        ]

        text = job_description.lower()

        for pattern in patterns:
            match = re.search(
                pattern,
                text,
            )

            if match:
                return (
                    match.group(1)
                    .strip()
                    .title()
                )

        return ""

    # -------------------------------------------------------------
    # Progression
    # -------------------------------------------------------------

    def evaluate_progression(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Evaluate career growth.
        """

        history = candidate.get(
            "career_history",
            [],
        )

        if len(history) < 2:
            return 50.0

        levels = []

        for role in history:
            title = str(
                role.get(
                    "title",
                    "",
                )
            ).lower()

            levels.append(
                self._extract_seniority_level(
                    title
                )
            )

        if not levels:
            return 50.0

        growth = levels[-1] - levels[0]

        if growth >= 4:
            return 100.0

        if growth >= 2:
            return 85.0

        if growth >= 1:
            return 70.0

        if growth == 0:
            return 50.0

        return 30.0

    # -------------------------------------------------------------
    # Stability
    # -------------------------------------------------------------

    def evaluate_stability(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Analyze tenure stability.
        """

        history = candidate.get(
            "career_history",
            [],
        )

        durations = []

        for role in history:
            duration = role.get(
                "duration_months",
                0,
            )

            try:
                durations.append(
                    float(duration)
                )
            except (
                TypeError,
                ValueError,
            ):
                continue

        if not durations:
            return 50.0

        avg_duration = mean(
            durations
        )

        if avg_duration >= 48:
            return 100.0

        if avg_duration >= 36:
            return 90.0

        if avg_duration >= 24:
            return 75.0

        if avg_duration >= 12:
            return 60.0

        return 30.0

    # -------------------------------------------------------------
    # Statistics
    # -------------------------------------------------------------

    def get_statistics(
        self,
        results: List[
            ExperienceScoreResult
        ],
    ) -> Dict[str, float]:
        """
        Score statistics.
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
            r.experience_score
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

    # -------------------------------------------------------------
    # Internal Scoring
    # -------------------------------------------------------------

    def _evaluate_years_match(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> float:
        """
        Evaluate experience years.
        """

        required = (
            self.extract_required_experience(
                job_description
            )
        )

        candidate_years = float(
            candidate.get(
                "profile",
                {},
            ).get(
                "years_of_experience",
                0,
            )
        )

        if required is None:
            return 70.0

        ratio = (
            candidate_years
            / max(
                required,
                1,
            )
        )

        if ratio >= 1.5:
            return 100.0

        if ratio >= 1.0:
            return (
                85.0
                + (
                    ratio
                    - 1.0
                )
                * 30
            )

        return max(
            0.0,
            ratio * 85.0,
        )

    def _evaluate_title_match(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> float:
        """
        Evaluate title relevance.
        """

        current_title = (
            candidate.get(
                "profile",
                {},
            ).get(
                "current_title",
                "",
            )
        )

        job_title = (
            self.extract_job_title(
                job_description
            )
        )

        if not (
            current_title
            and job_title
        ):
            return 50.0

        current_norm = (
            self._normalize_title(
                current_title
            )
        )

        job_norm = (
            self._normalize_title(
                job_title
            )
        )

        if (
            current_norm.lower()
            == job_norm.lower()
        ):
            return 100.0

        current_tokens = set(
            current_norm.lower().split()
        )

        job_tokens = set(
            job_norm.lower().split()
        )

        overlap = len(
            current_tokens
            & job_tokens
        )

        union = len(
            current_tokens
            | job_tokens
        )

        similarity = (
            overlap / union
            if union
            else 0
        )

        seniority_gap = abs(
            self._extract_seniority_level(
                current_title
            )
            - self._extract_seniority_level(
                job_title
            )
        )

        seniority_bonus = max(
            0,
            20 - seniority_gap * 5,
        )

        return min(
            100.0,
            similarity * 80
            + seniority_bonus,
        )

    def _evaluate_industry_relevance(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> float:
        """
        Industry relevance.
        """

        job_industries = (
            self._extract_industries(
                job_description
            )
        )

        if not job_industries:
            return 70.0

        candidate_industries = set()

        profile = candidate.get(
            "profile",
            {},
        )

        current_industry = (
            profile.get(
                "current_industry",
                "",
            )
        )

        if current_industry:
            candidate_industries.add(
                current_industry.lower()
            )

        for role in candidate.get(
            "career_history",
            [],
        ):
            industry = role.get(
                "industry",
                "",
            )

            if industry:
                candidate_industries.add(
                    str(
                        industry
                    ).lower()
                )

        matches = 0

        for industry in (
            job_industries
        ):
            if any(
                industry.lower()
                in candidate_industry
                or candidate_industry
                in industry.lower()
                for candidate_industry in
                candidate_industries
            ):
                matches += 1

        return (
            matches
            / len(job_industries)
        ) * 100

    def _evaluate_company_quality(
        self,
        candidate: CandidateProfile,
    ) -> float:
        """
        Company size proxy score.
        """

        history = candidate.get(
            "career_history",
            [],
        )

        if not history:
            return 50.0

        scores = []

        for role in history:

            size = str(
                role.get(
                    "company_size",
                    "",
                )
            )

            scores.append(
                COMPANY_SIZE_SCORES.get(
                    size,
                    50,
                )
            )

        return mean(scores)

    # -------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------

    def _normalize_title(
        self,
        title: str,
    ) -> str:
        """
        Normalize titles.
        """

        key = (
            title.strip()
            .lower()
        )

        return TITLE_NORMALIZATION.get(
            key,
            title.strip(),
        )

    def _extract_seniority_level(
        self,
        title: str,
    ) -> int:
        """
        Seniority level extraction.
        """

        text = title.lower()

        for keyword, level in (
            SENIORITY_LEVELS.items()
        ):
            if keyword in text:
                return level

        return 3

    def _extract_industries(
        self,
        text: str,
    ) -> List[str]:
        """
        Industry extraction.
        """

        text = text.lower()

        industries = set()

        for keyword, industry in (
            INDUSTRY_KEYWORDS.items()
        ):
            if keyword in text:
                industries.add(
                    industry
                )

        return list(
            industries
        )

    @staticmethod
    def _get_candidate_id(
        candidate: CandidateProfile,
    ) -> str:
        """
        Safe candidate ID extraction.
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


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidate = {
        "candidate_id": "C001",
        "profile": {
            "years_of_experience": 8,
            "current_title":
                "Senior Backend Engineer",
            "current_industry":
                "Cloud",
        },
        "career_history": [
            {
                "title":
                    "Software Engineer",
                "duration_months":
                    24,
                "industry":
                    "IT Services",
                "company_size":
                    "501-1000",
            },
            {
                "title":
                    "Senior Backend Engineer",
                "duration_months":
                    48,
                "industry":
                    "Cloud",
                "company_size":
                    "5001-10000",
            },
        ],
    }

    job_description = """
    Looking for a Senior Backend Engineer with
    5+ years experience in Cloud and AWS.
    """

    scorer = ExperienceScorer()

    result = scorer.score_candidate(
        candidate,
        job_description,
    )

    print("\nExperience Score Result\n")
    print(result)

    ranked = scorer.rank_candidates(
        [candidate],
        job_description,
    )

    print("\nStatistics\n")
    print(
        scorer.get_statistics(
            ranked
        )
    )
"""
skill_score.py

Production-quality skill matching and scoring module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Answers the question:

    "Does this candidate possess the skills required for this role?"

Outputs a recruiter-friendly score between 0 and 100.

Scoring Components
------------------
1. Skill Coverage      (50%)
2. Proficiency Level   (25%)
3. Endorsements        (15%)
4. Experience Duration (10%)

Features
--------
- Automatic skill extraction from job descriptions
- Skill normalization and alias resolution
- Exact, alias, and partial matching
- Proficiency weighting
- Endorsement confidence weighting
- Experience duration weighting
- Batch scoring and ranking
- Statistics generation

"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Set, Tuple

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

PROFICIENCY_WEIGHTS: Dict[str, float] = {
    "beginner": 0.40,
    "intermediate": 0.70,
    "advanced": 0.90,
    "expert": 1.00,
}

DEFAULT_PROFICIENCY_WEIGHT = 0.50

MAX_ENDORSEMENT_MULTIPLIER = 1.50

# ---------------------------------------------------------------------
# Skill Alias Map
# ---------------------------------------------------------------------

SKILL_ALIASES: Dict[str, str] = {
    # Python
    "python": "Python",
    "py": "Python",

    # FastAPI
    "fastapi": "FastAPI",

    # Flask
    "flask": "Flask",

    # Django
    "django": "Django",

    # SQL
    "sql": "SQL",

    # PostgreSQL
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "pgsql": "PostgreSQL",

    # MySQL
    "mysql": "MySQL",

    # MongoDB
    "mongodb": "MongoDB",
    "mongo": "MongoDB",

    # Docker
    "docker": "Docker",

    # Kubernetes
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",

    # AWS
    "aws": "AWS",
    "amazon web services": "AWS",

    # Azure
    "azure": "Azure",

    # GCP
    "gcp": "GCP",
    "google cloud": "GCP",

    # Spark
    "spark": "Spark",
    "apache spark": "Spark",

    # Hadoop
    "hadoop": "Hadoop",

    # Airflow
    "airflow": "Airflow",
    "apache airflow": "Airflow",

    # ML
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",

    # Deep Learning
    "deep learning": "Deep Learning",
    "dl": "Deep Learning",

    # NLP
    "nlp": "NLP",
    "natural language processing": "NLP",

    # Data Science
    "data science": "Data Science",

    # React
    "react": "React",
    "reactjs": "React",

    # NextJS
    "nextjs": "NextJS",
    "next.js": "NextJS",

    # TypeScript
    "typescript": "TypeScript",
    "ts": "TypeScript",

    # JavaScript
    "javascript": "JavaScript",
    "js": "JavaScript",

    # Java
    "java": "Java",

    # C++
    "c++": "C++",

    # Git
    "git": "Git",

    # Linux
    "linux": "Linux",
}

# ---------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class SkillScoreResult:
    """
    Result of skill evaluation.
    """

    candidate_id: str
    skill_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    coverage_ratio: float


# ---------------------------------------------------------------------
# Skill Scorer
# ---------------------------------------------------------------------


class SkillScorer:
    """
    Recruiter-style skill matching engine.

    Evaluates:
        - Required skill coverage
        - Skill proficiency
        - Endorsements
        - Experience duration
    """

    def __init__(self) -> None:
        self.skill_aliases = SKILL_ALIASES

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def extract_job_skills(
        self,
        job_description: str,
    ) -> List[str]:
        """
        Extract and normalize skills from a job description.

        Parameters
        ----------
        job_description : str

        Returns
        -------
        List[str]
        """
        if not isinstance(job_description, str):
            raise ValueError(
                "job_description must be a string."
            )

        if not job_description.strip():
            logger.warning(
                "Empty job description received."
            )
            return []

        text = job_description.lower()

        extracted: Set[str] = set()

        for alias, normalized in (
            self.skill_aliases.items()
        ):
            pattern = (
                r"(?<!\w)"
                + re.escape(alias)
                + r"(?!\w)"
            )

            if re.search(pattern, text):
                extracted.add(normalized)

        return sorted(extracted)

    def compute_skill_match(
        self,
        candidate_skills: Iterable[str],
        job_skills: Iterable[str],
    ) -> Tuple[
        List[str],
        List[str],
        float,
        Dict[str, float],
    ]:
        """
        Compute matching details.

        Returns
        -------
        (
            matched_skills,
            missing_skills,
            coverage_ratio,
            skill_match_scores
        )
        """
        normalized_candidate = {
            self._normalize_skill(skill)
            for skill in candidate_skills
            if skill
        }

        normalized_job = [
            self._normalize_skill(skill)
            for skill in job_skills
            if skill
        ]

        matched: List[str] = []
        missing: List[str] = []
        match_scores: Dict[str, float] = {}

        for job_skill in normalized_job:

            if job_skill in normalized_candidate:
                matched.append(job_skill)
                match_scores[job_skill] = 1.00
                continue

            partial_match_found = False

            for candidate_skill in (
                normalized_candidate
            ):
                if (
                    job_skill.lower()
                    in candidate_skill.lower()
                    or candidate_skill.lower()
                    in job_skill.lower()
                ):
                    matched.append(job_skill)
                    match_scores[job_skill] = 0.70
                    partial_match_found = True
                    break

            if not partial_match_found:
                missing.append(job_skill)

        coverage_ratio = (
            len(matched) / len(normalized_job)
            if normalized_job
            else 0.0
        )

        return (
            matched,
            missing,
            coverage_ratio,
            match_scores,
        )

    def score_candidate(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> SkillScoreResult:
        """
        Score a single candidate.
        """
        try:
            job_skills = self.extract_job_skills(
                job_description
            )

            candidate_skill_map = (
                self._extract_candidate_skills(
                    candidate
                )
            )

            (
                matched_skills,
                missing_skills,
                coverage_ratio,
                skill_match_scores,
            ) = self.compute_skill_match(
                candidate_skill_map.keys(),
                job_skills,
            )

            score = self._calculate_final_score(
                matched_skills=matched_skills,
                job_skills=job_skills,
                candidate_skill_map=(
                    candidate_skill_map
                ),
                skill_match_scores=(
                    skill_match_scores
                ),
            )

            return SkillScoreResult(
                candidate_id=(
                    self._get_candidate_id(
                        candidate
                    )
                ),
                skill_score=round(
                    score,
                    2,
                ),
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                coverage_ratio=round(
                    coverage_ratio,
                    4,
                ),
            )

        except Exception as exc:
            logger.exception(
                "Failed scoring candidate."
            )
            raise RuntimeError(
                "Skill scoring failed."
            ) from exc

    def score_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
        job_description: str,
    ) -> List[SkillScoreResult]:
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
        candidates: List[
            CandidateProfile
        ],
        job_description: str,
    ) -> List[SkillScoreResult]:
        """
        Rank candidates by skill score.
        """
        results = self.score_candidates(
            candidates,
            job_description,
        )

        return sorted(
            results,
            key=lambda result:
            result.skill_score,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            SkillScoreResult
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
            result.skill_score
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
                    float(np.std(scores)),
                    2,
                ),
        }

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    def _extract_candidate_skills(
        self,
        candidate: CandidateProfile,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Extract candidate skills into lookup map.
        """

        skills = candidate.get(
            "skills",
            [],
        )

        skill_map = {}

        for skill in skills:

            if not isinstance(
                skill,
                dict,
            ):
                continue

            name = self._normalize_skill(
                str(
                    skill.get(
                        "name",
                        "",
                    )
                )
            )

            if not name:
                continue

            skill_map[name] = skill

        return skill_map

    def _calculate_final_score(
        self,
        matched_skills: List[str],
        job_skills: List[str],
        candidate_skill_map: Dict[
            str,
            Dict[str, Any]
        ],
        skill_match_scores: Dict[
            str,
            float
        ],
    ) -> float:
        """
        Final weighted score.

        Coverage      : 50%
        Proficiency   : 25%
        Endorsements  : 15%
        Duration      : 10%
        """

        if not job_skills:
            return 0.0

        coverage_ratio = (
            len(matched_skills)
            / len(job_skills)
        )

        coverage_component = (
            coverage_ratio * 100
        )

        proficiency_values = []
        endorsement_values = []
        duration_values = []

        for skill_name in matched_skills:

            skill = candidate_skill_map.get(
                skill_name,
                {},
            )

            match_quality = (
                skill_match_scores.get(
                    skill_name,
                    0.0,
                )
            )

            proficiency = (
                self._proficiency_weight(
                    skill.get(
                        "proficiency",
                        "",
                    )
                )
            )

            endorsements = int(
                skill.get(
                    "endorsements",
                    0,
                )
            )

            duration = float(
                skill.get(
                    "duration_months",
                    0,
                )
            )

            proficiency_values.append(
                proficiency
                * match_quality
            )

            endorsement_values.append(
                self._endorsement_factor(
                    endorsements
                )
            )

            duration_values.append(
                self._duration_factor(
                    duration
                )
            )

        avg_proficiency = (
            mean(proficiency_values)
            if proficiency_values
            else 0.0
        )

        avg_endorsement = (
            mean(endorsement_values)
            if endorsement_values
            else 1.0
        )

        avg_duration = (
            mean(duration_values)
            if duration_values
            else 0.0
        )

        proficiency_component = (
            avg_proficiency * 100
        )

        endorsement_component = (
            (
                avg_endorsement
                / MAX_ENDORSEMENT_MULTIPLIER
            )
            * 100
        )

        duration_component = (
            avg_duration * 100
        )

        final_score = (
            coverage_component * 0.50
            + proficiency_component
            * 0.25
            + endorsement_component
            * 0.15
            + duration_component
            * 0.10
        )

        return max(
            0.0,
            min(
                100.0,
                final_score,
            ),
        )

    @staticmethod
    def _proficiency_weight(
        proficiency: str,
    ) -> float:
        """
        Convert proficiency into weight.
        """
        if not proficiency:
            return (
                DEFAULT_PROFICIENCY_WEIGHT
            )

        return PROFICIENCY_WEIGHTS.get(
            proficiency.lower(),
            DEFAULT_PROFICIENCY_WEIGHT,
        )

    @staticmethod
    def _endorsement_factor(
        endorsements: int,
    ) -> float:
        """
        Diminishing returns.

        Formula:
            1 + log1p(x)/10

        Capped.
        """
        value = (
            1.0
            + math.log1p(
                max(
                    endorsements,
                    0,
                )
            )
            / 10.0
        )

        return min(
            value,
            MAX_ENDORSEMENT_MULTIPLIER,
        )

    @staticmethod
    def _duration_factor(
        duration_months: float,
    ) -> float:
        """
        Log-scaled duration score.

        ~60 months reaches close to 1.
        """
        duration_months = max(
            duration_months,
            0.0,
        )

        return min(
            math.log1p(
                duration_months
            )
            / math.log1p(60),
            1.0,
        )

    def _normalize_skill(
        self,
        skill: str,
    ) -> str:
        """
        Normalize skill names.
        """
        normalized = (
            skill.strip()
            .lower()
        )

        return self.skill_aliases.get(
            normalized,
            skill.strip(),
        )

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


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    sample_candidates = [
        {
            "candidate_id": "C001",
            "skills": [
                {
                    "name": "Python",
                    "proficiency": "expert",
                    "endorsements": 45,
                    "duration_months": 72,
                },
                {
                    "name": "FastAPI",
                    "proficiency": "advanced",
                    "endorsements": 20,
                    "duration_months": 36,
                },
                {
                    "name": "AWS",
                    "proficiency": "advanced",
                    "endorsements": 18,
                    "duration_months": 30,
                },
                {
                    "name": "Docker",
                    "proficiency": "advanced",
                    "endorsements": 15,
                    "duration_months": 24,
                },
            ],
        },
        {
            "candidate_id": "C002",
            "skills": [
                {
                    "name": "Java",
                    "proficiency": "expert",
                    "endorsements": 30,
                    "duration_months": 60,
                },
                {
                    "name": "Spring",
                    "proficiency": "advanced",
                    "endorsements": 25,
                    "duration_months": 48,
                },
            ],
        },
    ]

    job_description = """
    Looking for a Senior Backend Engineer with
    Python, FastAPI, PostgreSQL, AWS, Docker
    and Kubernetes experience.
    """

    scorer = SkillScorer()

    ranked = scorer.rank_candidates(
        sample_candidates,
        job_description,
    )

    print("\nSkill Ranking Results\n")

    for result in ranked:
        print(
            f"{result.candidate_id} | "
            f"Score={result.skill_score:.2f} | "
            f"Coverage={result.coverage_ratio:.2f}"
        )
        print(
            f"Matched: {result.matched_skills}"
        )
        print(
            f"Missing: {result.missing_skills}"
        )
        print()

    print(
        "Statistics:",
        scorer.get_statistics(ranked),
    )
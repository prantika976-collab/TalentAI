"""
candidate_agent.py

Purpose
-------
Convert parsed candidate data into a structured recruiter-ready
candidate profile for TalentMatch AI.

Repository Location
-------------------
agents/candidate_agent.py

Pipeline
--------
Candidate Dataset
        ↓
candidate_parser.py
        ↓
feature_engineering.py
        ↓
skill_extractor.py
        ↓
CandidateAgent
        ↓
Structured Candidate Profile
        ↓
matching_agent.py

Features
--------
- Candidate summarization
- Seniority detection
- Skill analysis
- Domain expertise extraction
- Strength detection
- Weakness detection
- Profile completeness scoring
- Recruiter summary generation
- Analysis confidence scoring
- Batch processing
- Statistics generation

Python Version
--------------
Python 3.11+
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from statistics import mean, median
from typing import Any, Dict, List

import numpy as np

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

DOMAIN_KEYWORDS = {
    "cloud computing": [
        "aws",
        "azure",
        "gcp",
        "cloud",
        "kubernetes",
        "docker",
    ],
    "machine learning": [
        "machine learning",
        "tensorflow",
        "pytorch",
        "nlp",
        "ai",
        "ml",
    ],
    "data engineering": [
        "spark",
        "airflow",
        "etl",
        "data warehouse",
        "hadoop",
    ],
    "cybersecurity": [
        "security",
        "cybersecurity",
        "soc",
        "siem",
    ],
    "fintech": [
        "banking",
        "finance",
        "payments",
        "fintech",
    ],
    "web development": [
        "react",
        "node",
        "django",
        "fastapi",
        "flask",
    ],
}

# ---------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------


@dataclass(slots=True)
class CandidateProfileSummary:
    """
    Recruiter-ready candidate profile.
    """

    candidate_id: str
    candidate_name: str
    headline: str

    seniority_level: str
    years_of_experience: float

    primary_skills: List[str]
    secondary_skills: List[str]

    domain_expertise: List[str]

    strengths: List[str]
    weaknesses: List[str]

    profile_completeness_score: float

    recruiter_summary: str


@dataclass(slots=True)
class CandidateAnalysisResult:
    """
    Candidate analysis output.
    """

    candidate_profile: CandidateProfileSummary

    skill_count: int
    domain_count: int

    strength_count: int
    weakness_count: int

    analysis_confidence: float


# ---------------------------------------------------------------------
# Candidate Agent
# ---------------------------------------------------------------------


class CandidateAgent:
    """
    Converts candidate records into
    recruiter-friendly candidate profiles.
    """

    def __init__(self) -> None:
        logger.info(
            "CandidateAgent initialized."
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def analyze_candidate(
        self,
        candidate: Any,
    ) -> CandidateAnalysisResult:
        """
        Analyze a single candidate.
        """

        try:
            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            profile = self._get_profile(
                candidate
            )

            years = (
                self._get_years_of_experience(
                    profile
                )
            )

            seniority = (
                self._determine_seniority(
                    years
                )
            )

            skills = (
                self._extract_skills(
                    candidate
                )
            )

            domains = (
                self._extract_domains(
                    candidate,
                    skills,
                )
            )

            strengths = (
                self._generate_strengths(
                    candidate,
                    skills,
                    domains,
                    years,
                )
            )

            weaknesses = (
                self._generate_weaknesses(
                    candidate,
                    skills,
                    domains,
                    years,
                )
            )

            completeness = (
                self._calculate_profile_completeness(
                    candidate
                )
            )

            summary = (
                self._generate_summary(
                    candidate,
                    seniority,
                    years,
                    skills,
                    domains,
                    completeness,
                )
            )

            candidate_profile = (
                CandidateProfileSummary(
                    candidate_id=
                    candidate_id,
                    candidate_name=
                    self._get_candidate_name(
                        candidate
                    ),
                    headline=
                    str(
                        profile.get(
                            "headline",
                            "",
                        )
                    ),
                    seniority_level=
                    seniority,
                    years_of_experience=
                    years,
                    primary_skills=
                    skills[:5],
                    secondary_skills=
                    skills[5:10],
                    domain_expertise=
                    domains,
                    strengths=
                    strengths,
                    weaknesses=
                    weaknesses,
                    profile_completeness_score=
                    completeness,
                    recruiter_summary=
                    summary,
                )
            )

            confidence = (
                self._calculate_confidence(
                    len(skills),
                    len(domains),
                    completeness,
                )
            )

            return CandidateAnalysisResult(
                candidate_profile=
                candidate_profile,
                skill_count=
                len(skills),
                domain_count=
                len(domains),
                strength_count=
                len(strengths),
                weakness_count=
                len(weaknesses),
                analysis_confidence=
                confidence,
            )

        except Exception as exc:
            logger.exception(
                "Candidate analysis failed."
            )

            raise RuntimeError(
                "Failed to analyze "
                "candidate."
            ) from exc

    def analyze_candidates(
        self,
        candidates: List[Any],
    ) -> List[
        CandidateAnalysisResult
    ]:
        """
        Analyze multiple candidates.
        """

        results = []

        for candidate in candidates:
            try:
                results.append(
                    self.analyze_candidate(
                        candidate
                    )
                )

            except Exception:
                logger.exception(
                    "Failed candidate "
                    "analysis."
                )

        return results

    def get_statistics(
        self,
        results:
        List[
            CandidateAnalysisResult
        ],
    ) -> Dict[str, float]:
        """
        Generate aggregate statistics.
        """

        if not results:
            return {
                "mean_completeness": 0.0,
                "median_completeness": 0.0,
                "max_completeness": 0.0,
                "min_completeness": 0.0,
                "std_completeness": 0.0,
            }

        scores = [
            r.candidate_profile
            .profile_completeness_score
            for r in results
        ]

        return {
            "mean_completeness":
            round(
                float(
                    mean(scores)
                ),
                2,
            ),
            "median_completeness":
            round(
                float(
                    median(scores)
                ),
                2,
            ),
            "max_completeness":
            round(
                float(
                    max(scores)
                ),
                2,
            ),
            "min_completeness":
            round(
                float(
                    min(scores)
                ),
                2,
            ),
            "std_completeness":
            round(
                float(
                    np.std(scores)
                ),
                2,
            ),
        }

    # -----------------------------------------------------------------
    # Candidate Extraction
    # -----------------------------------------------------------------

    def _get_candidate_id(
        self,
        candidate: Any,
    ) -> str:
        """
        Extract candidate ID.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return str(
                candidate.get(
                    "candidate_id",
                    "UNKNOWN",
                )
            )

        return str(
            getattr(
                candidate,
                "candidate_id",
                "UNKNOWN",
            )
        )

    def _get_profile(
        self,
        candidate: Any,
    ) -> Dict[str, Any]:
        """
        Extract profile section.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return candidate.get(
                "profile",
                {},
            )

        return getattr(
            candidate,
            "profile",
            {},
        )

    def _get_candidate_name(
        self,
        candidate: Any,
    ) -> str:
        """
        Extract candidate name.
        """

        profile = (
            self._get_profile(
                candidate
            )
        )

        return str(
            profile.get(
                "name",
                "Unknown Candidate",
            )
        )

    def _get_years_of_experience(
        self,
        profile: Dict[str, Any],
    ) -> float:
        """
        Extract years of experience.
        """

        try:
            return float(
                profile.get(
                    "years_of_experience",
                    0,
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            return 0.0

    def _extract_skills(
        self,
        candidate: Any,
    ) -> List[str]:
        """
        Extract normalized skills.
        """

        skills_section = {}

        if isinstance(
            candidate,
            dict,
        ):
            skills_section = (
                candidate.get(
                    "skills",
                    [],
                )
            )

        normalized = []

        for skill in skills_section:

            if isinstance(
                skill,
                dict,
            ):
                name = (
                    str(
                        skill.get(
                            "name",
                            "",
                        )
                    )
                    .strip()
                    .lower()
                )

                if name:
                    normalized.append(
                        name
                    )

        return sorted(
            list(
                set(
                    normalized
                )
            )
        )

    def _extract_domains(
        self,
        candidate: Any,
        skills: List[str],
    ) -> List[str]:
        """
        Detect domain expertise.
        """

        text_parts = []

        profile = (
            self._get_profile(
                candidate
            )
        )

        text_parts.append(
            str(
                profile.get(
                    "headline",
                    "",
                )
            )
        )

        text_parts.append(
            str(
                profile.get(
                    "summary",
                    "",
                )
            )
        )

        text_parts.extend(
            skills
        )

        text = (
            " ".join(
                text_parts
            )
            .lower()
        )

        domains = []

        for (
            domain,
            keywords,
        ) in DOMAIN_KEYWORDS.items():

            for keyword in keywords:

                if keyword in text:
                    domains.append(
                        domain
                    )
                    break

        return sorted(
            list(set(domains))
        )

    # -----------------------------------------------------------------
    # Seniority
    # -----------------------------------------------------------------

    def _determine_seniority(
        self,
        years: float,
    ) -> str:
        """
        Determine candidate seniority.
        """

        if years < 1:
            return "Intern"

        if years < 3:
            return "Junior"

        if years < 6:
            return "Mid"

        if years < 10:
            return "Senior"

        return "Lead"

    # -----------------------------------------------------------------
    # Strengths
    # -----------------------------------------------------------------

    def _generate_strengths(
        self,
        candidate: Any,
        skills: List[str],
        domains: List[str],
        years: float,
    ) -> List[str]:
        """
        Generate strengths.
        """

        strengths = []

        if len(skills) >= 8:
            strengths.append(
                "Strong technical skill coverage"
            )

        if (
            "cloud computing"
            in domains
        ):
            strengths.append(
                "Broad cloud expertise"
            )

        certifications = (
            candidate.get(
                "certifications",
                [],
            )
            if isinstance(
                candidate,
                dict,
            )
            else []
        )

        if certifications:
            strengths.append(
                "Relevant certifications"
            )

        if years >= 8:
            strengths.append(
                "Leadership experience"
            )

        engagement = (
            self._engagement_score(
                candidate
            )
        )

        if engagement >= 75:
            strengths.append(
                "High engagement score"
            )

        completeness = (
            self
            ._calculate_profile_completeness(
                candidate
            )
        )

        if completeness >= 80:
            strengths.append(
                "Strong profile completeness"
            )

        return strengths

    def _generate_weaknesses(
        self,
        candidate: Any,
        skills: List[str],
        domains: List[str],
        years: float,
    ) -> List[str]:
        """
        Generate weaknesses.
        """

        weaknesses = []

        certifications = (
            candidate.get(
                "certifications",
                [],
            )
            if isinstance(
                candidate,
                dict,
            )
            else []
        )

        if not certifications:
            weaknesses.append(
                "Missing certifications"
            )

        if years < 2:
            weaknesses.append(
                "Limited experience"
            )

        if len(skills) < 3:
            weaknesses.append(
                "Sparse skill profile"
            )

        engagement = (
            self._engagement_score(
                candidate
            )
        )

        if engagement < 40:
            weaknesses.append(
                "Low engagement"
            )

        if not domains:
            weaknesses.append(
                "Missing domain specialization"
            )

        completeness = (
            self
            ._calculate_profile_completeness(
                candidate
            )
        )

        if completeness < 50:
            weaknesses.append(
                "Sparse profile"
            )

        return weaknesses

    # -----------------------------------------------------------------
    # Completeness
    # -----------------------------------------------------------------

    def _calculate_profile_completeness(
        self,
        candidate: Any,
    ) -> float:
        """
        Profile completeness score.
        """

        checks = []

        if not isinstance(
            candidate,
            dict,
        ):
            return 50.0

        checks.append(
            bool(
                candidate.get(
                    "profile"
                )
            )
        )

        checks.append(
            bool(
                candidate.get(
                    "skills"
                )
            )
        )

        checks.append(
            bool(
                candidate.get(
                    "education"
                )
            )
        )

        checks.append(
            bool(
                candidate.get(
                    "certifications"
                )
            )
        )

        checks.append(
            bool(
                candidate.get(
                    "career_history"
                )
            )
        )

        checks.append(
            bool(
                candidate.get(
                    "behavioral_signals"
                )
            )
        )

        score = (
            sum(checks)
            / len(checks)
        ) * 100

        return round(
            float(score),
            2,
        )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------

    def _generate_summary(
        self,
        candidate: Any,
        seniority: str,
        years: float,
        skills: List[str],
        domains: List[str],
        completeness: float,
    ) -> str:
        """
        Generate recruiter summary.
        """

        profile = (
            self._get_profile(
                candidate
            )
        )

        headline = str(
            profile.get(
                "headline",
                "",
            )
        ).lower()

        role = (
            headline
            if headline
            else "professional"
        )

        skill_text = (
            ", ".join(
                skills[:4]
            )
            if skills
            else "general skills"
        )

        domain_text = (
            domains[0]
            if domains
            else "industry"
        )

        return (
            f"{seniority} {role} with "
            f"{int(years)} years of experience "
            f"in {skill_text}. "
            f"Demonstrates expertise in "
            f"{domain_text} and "
            f"profile completeness "
            f"of {int(completeness)}%."
        )

    # -----------------------------------------------------------------
    # Confidence
    # -----------------------------------------------------------------

    def _calculate_confidence(
        self,
        skill_count: int,
        domain_count: int,
        completeness: float,
    ) -> float:
        """
        Analysis confidence score.
        """

        score = 0.0

        score += min(
            skill_count * 5,
            40,
        )

        score += min(
            domain_count * 10,
            20,
        )

        score += (
            completeness
            * 0.4
        )

        return round(
            min(
                score,
                100.0,
            ),
            2,
        )

    # -----------------------------------------------------------------
    # Signals
    # -----------------------------------------------------------------

    def _engagement_score(
        self,
        candidate: Any,
    ) -> float:
        """
        Extract engagement signal.
        """

        if not isinstance(
            candidate,
            dict,
        ):
            return 50.0

        signals = (
            candidate.get(
                "behavioral_signals",
                {},
            )
        )

        try:
            return float(
                signals.get(
                    "engagement_score",
                    50,
                )
            )

        except (
            TypeError,
            ValueError,
        ):
            return 50.0


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        {
            "candidate_id": "C001",
            "profile": {
                "name":
                "Alice Johnson",
                "headline":
                "Backend Engineer",
                "years_of_experience":
                8,
            },
            "skills": [
                {"name": "Python"},
                {"name": "FastAPI"},
                {"name": "AWS"},
                {"name": "Docker"},
                {"name": "Kubernetes"},
                {"name": "PostgreSQL"},
                {"name": "Linux"},
                {"name": "Terraform"},
            ],
            "certifications": [
                {
                    "name":
                    "AWS Solutions Architect"
                }
            ],
            "education": [
                {
                    "degree":
                    "B.Tech"
                }
            ],
            "career_history": [
                {
                    "title":
                    "Backend Engineer"
                }
            ],
            "behavioral_signals": {
                "engagement_score":
                88
            },
        },
        {
            "candidate_id": "C002",
            "profile": {
                "name":
                "Bob Smith",
                "headline":
                "Software Developer",
                "years_of_experience":
                1,
            },
            "skills": [
                {"name": "Python"}
            ],
            "education": [],
            "certifications": [],
            "career_history": [],
            "behavioral_signals": {
                "engagement_score":
                35
            },
        },
    ]

    agent = CandidateAgent()

    results = (
        agent.analyze_candidates(
            candidates
        )
    )

    print(
        "\n=== CANDIDATE ANALYSIS ===\n"
    )

    for result in results:

        profile = (
            result
            .candidate_profile
        )

        print(
            f"Candidate: "
            f"{profile.candidate_id}"
        )

        print(
            f"Seniority: "
            f"{profile.seniority_level}"
        )

        print(
            f"Experience: "
            f"{profile.years_of_experience}"
        )

        print(
            f"Skills: "
            f"{profile.primary_skills}"
        )

        print(
            f"Domains: "
            f"{profile.domain_expertise}"
        )

        print(
            f"Completeness: "
            f"{profile.profile_completeness_score}"
        )

        print(
            "Strengths:"
        )

        for item in (
            profile.strengths
        ):
            print(
                f"- {item}"
            )

        print(
            "Weaknesses:"
        )

        for item in (
            profile.weaknesses
        ):
            print(
                f"- {item}"
            )

        print(
            f"\nSummary:\n"
            f"{profile.recruiter_summary}"
        )

        print(
            f"\nConfidence: "
            f"{result.analysis_confidence}"
        )

        print(
            "-" * 60
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        agent.get_statistics(
            results
        )
    )
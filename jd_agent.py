"""
jd_agent.py

Purpose
-------
Convert raw recruiter job descriptions into structured hiring
requirements for TalentMatch AI.

Repository Location
-------------------
agents/jd_agent.py

Pipeline
--------
Recruiter Job Description
        ↓
     JDAgent
        ↓
Structured Job Requirements
        ↓
matching_agent.py
ranking_agent.py

Features
--------
- Job title extraction
- Seniority detection
- Experience requirement extraction
- Skill extraction
- Domain detection
- Recruiter keyword extraction
- Confidence scoring
- Batch statistics

Python Version
--------------
Python 3.11+
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List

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

JOB_TITLES = {
    "backend engineer",
    "software engineer",
    "full stack engineer",
    "frontend engineer",
    "data scientist",
    "data analyst",
    "machine learning engineer",
    "ml engineer",
    "ai engineer",
    "devops engineer",
    "cloud engineer",
    "site reliability engineer",
    "platform engineer",
    "product manager",
    "technical product manager",
    "engineering manager",
    "project manager",
    "qa engineer",
    "security engineer",
    "cybersecurity engineer",
}

SENIORITY_LEVELS = [
    "intern",
    "junior",
    "mid",
    "senior",
    "lead",
    "principal",
    "manager",
    "director",
]

SKILLS = {
    "python",
    "java",
    "javascript",
    "typescript",
    "sql",
    "postgresql",
    "mysql",
    "mongodb",
    "redis",
    "fastapi",
    "django",
    "flask",
    "spring",
    "aws",
    "azure",
    "gcp",
    "docker",
    "kubernetes",
    "terraform",
    "airflow",
    "spark",
    "hadoop",
    "react",
    "node.js",
    "nodejs",
    "angular",
    "vue",
    "tensorflow",
    "pytorch",
    "scikit-learn",
    "machine learning",
    "deep learning",
    "nlp",
    "llm",
    "git",
    "linux",
    "ci/cd",
    "graphql",
    "rest",
}

DOMAINS = {
    "fintech",
    "healthcare",
    "retail",
    "banking",
    "insurance",
    "ai",
    "machine learning",
    "cloud computing",
    "cybersecurity",
    "saas",
    "ecommerce",
    "telecom",
    "edtech",
    "analytics",
}

STOP_WORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "with",
    "for",
    "to",
    "of",
    "in",
    "on",
    "at",
    "by",
    "is",
    "are",
    "be",
    "will",
    "should",
    "must",
    "looking",
    "candidate",
    "experience",
    "required",
    "preferred",
    "years",
    "role",
    "team",
    "work",
    "ability",
    "strong",
}

# ---------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------


@dataclass(slots=True)
class JobRequirements:

    job_title: str
    seniority_level: str

    required_skills: List[str]
    preferred_skills: List[str]

    required_domains: List[str]

    minimum_experience: int
    maximum_experience: int

    education_requirements: List[str]

    keywords: List[str]

    raw_job_description: str


@dataclass(slots=True)
class JDAnalysisResult:
    """
    Result of job description analysis.
    """

    job_requirements: JobRequirements

    skill_count: int
    keyword_count: int

    experience_detected: bool

    analysis_confidence: float


# ---------------------------------------------------------------------
# JDAgent
# ---------------------------------------------------------------------


class JDAgent:
    """
    Analyze recruiter job descriptions and convert
    them into structured hiring requirements.
    """

    EXPERIENCE_PATTERNS = [
        re.compile(
            r"(\d+)\s*\+\s*years",
            re.IGNORECASE,
        ),
        re.compile(
            r"minimum\s+(\d+)\s+years",
            re.IGNORECASE,
        ),
        re.compile(
            r"(\d+)\s*years\s+experience",
            re.IGNORECASE,
        ),
        re.compile(
            r"(\d+)\s*-\s*(\d+)\s*years",
            re.IGNORECASE,
        ),
    ]

    EDUCATION_PATTERNS = [
        "bachelor",
        "master",
        "phd",
        "b.tech",
        "m.tech",
        "computer science",
        "engineering",
    ]

    def __init__(self) -> None:
        logger.info("JDAgent initialized.")

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def analyze_job_description(
        self,
        job_description: str,
    ) -> JDAnalysisResult:
        """
        Analyze a job description.

        Parameters
        ----------
        job_description : str

        Returns
        -------
        JDAnalysisResult
        """

        requirements = self.extract_requirements(
            job_description
        )

        confidence = self._calculate_confidence(
            requirements
        )

        return JDAnalysisResult(
            job_requirements=requirements,
            skill_count=len(
                requirements.required_skills
            ),
            keyword_count=len(
                requirements.keywords
            ),
            experience_detected=(
                requirements.minimum_experience > 0
            ),
            analysis_confidence=confidence,
        )

    def extract_requirements(
        self,
        job_description: str,
    ) -> JobRequirements:
        """
        Extract structured job requirements.
        """

        jd = (job_description or "").strip()

        job_title = self._extract_job_title(jd)

        seniority = self._extract_seniority(jd)

        skills = self._extract_skills(jd)

        domains = self._extract_domains(jd)

        minimum_experience, maximum_experience = (
        self._extract_experience(jd)
        )

        education = (
            self._extract_education(
                jd
            )
        )

        keywords = (
            self.extract_keywords(
                jd
            )
        )

        return JobRequirements(
        job_title=job_title,
        seniority_level=seniority,
        required_skills=skills,
        preferred_skills=[],
        required_domains=domains,
        minimum_experience=minimum_experience,
        maximum_experience=maximum_experience,
        education_requirements=
        education,
        keywords=keywords,
        raw_job_description=jd,
        )

    def extract_keywords(
        self,
        job_description: str,
    ) -> List[str]:
        """
        Extract recruiter keywords.
        """

        text = (
            job_description or ""
        ).lower()

        tokens = re.findall(
            r"\b[a-zA-Z][a-zA-Z0-9.+#/-]*\b",
            text,
        )

        filtered = [
            token
            for token in tokens
            if token not in STOP_WORDS
            and len(token) > 2
        ]

        counts = Counter(filtered)

        keywords = [
            word
            for word, _
            in counts.most_common(30)
        ]

        return sorted(
            list(set(keywords))
        )

    def get_statistics(
        self,
        analyses: List[
            JDAnalysisResult
        ],
    ) -> Dict[str, float]:
        """
        Compute statistics over analyses.
        """

        if not analyses:
            return {
                "mean_skills": 0.0,
                "mean_keywords": 0.0,
                "max_skills": 0,
                "min_skills": 0,
                "std_skills": 0.0,
            }

        skill_counts = [
            a.skill_count
            for a in analyses
        ]

        keyword_counts = [
            a.keyword_count
            for a in analyses
        ]

        return {
            "mean_skills": round(
                mean(skill_counts),
                2,
            ),
            "mean_keywords": round(
                mean(keyword_counts),
                2,
            ),
            "max_skills": max(
                skill_counts
            ),
            "min_skills": min(
                skill_counts
            ),
            "std_skills": round(
                float(
                    np.std(
                        skill_counts
                    )
                ),
                2,
            ),
        }

    # -----------------------------------------------------------------
    # Extraction Helpers
    # -----------------------------------------------------------------

    def _extract_job_title(
        self,
        text: str,
    ) -> str:
        """
        Extract job title.
        """

        lowered = text.lower()

        matches = []

        for title in JOB_TITLES:
            if title in lowered:
                matches.append(
                    title
                )

        if not matches:
            return "Unknown"

        return max(
            matches,
            key=len,
        ).title()

    def _extract_seniority(
        self,
        text: str,
    ) -> str:
        """
        Extract seniority level.
        """

        lowered = text.lower()

        for level in reversed(
            SENIORITY_LEVELS
        ):
            if level in lowered:
                return (
                    level.title()
                )

        return "Not Specified"


    def _extract_experience(
    self,
    text: str,
    ) -> tuple[int, int]:

        lowered = text.lower()

    #
    # 7-10 years
    #
        range_match = re.search(
        r"(\d+)\s*-\s*(\d+)\s*years",
        lowered,
        )

        if range_match:
            return (
            int(range_match.group(1)),
            int(range_match.group(2)),
            )

    #
    # 5+ years
    #
        plus_match = re.search(
        r"(\d+)\s*\+\s*years",
        lowered,
        )

        if plus_match:
            return (
            int(plus_match.group(1)),
            0,
            )

    #
    # minimum 3 years
    #
        minimum_match = re.search(
        r"minimum\s+(\d+)\s+years",
        lowered,
        )

        if minimum_match:
            return (
            int(minimum_match.group(1)),
            0,
            )

    #
    # 3 years experience
    #
        years_match = re.search(
        r"(\d+)\s*years\s+experience",
        lowered,
        )

        if years_match:
            years = int(
            years_match.group(1)
          )

            return (
            years,
            years,
            )

        return (
        0,
        0,
        )

    def _extract_skills(
        self,
        text: str,
    ) -> List[str]:
        """
        Extract required skills.
        """

        lowered = text.lower()

        found = []

        for skill in SKILLS:
            if skill in lowered:
                found.append(
                    skill
                )

        return sorted(
            list(set(found))
        )

    def _extract_domains(
        self,
        text: str,
    ) -> List[str]:
        """
        Extract industry domains.
        """

        lowered = text.lower()

        domains = []

        for domain in DOMAINS:
            if domain in lowered:
                domains.append(
                    domain
                )

        return sorted(
            list(set(domains))
        )

    def _extract_education(
        self,
        text: str,
    ) -> List[str]:
        """
        Extract education requirements.
        """

        lowered = text.lower()

        found = []

        for item in (
            self.EDUCATION_PATTERNS
        ):
            if item in lowered:
                found.append(
                    item
                )

        return sorted(
            list(set(found))
        )

    # -----------------------------------------------------------------
    # Confidence
    # -----------------------------------------------------------------

    def _calculate_confidence(
        self,
        requirements:
        JobRequirements,
    ) -> float:
        """
        Calculate extraction confidence.
        """

        score = 0.0

        if (
            requirements.job_title
            != "Unknown"
        ):
            score += 30

        if (
            requirements.minimum_experience
            > 0
        ):
            score += 20

        score += min(
            len(
                requirements.required_skills
            )
            * 5,
            40,
        )

        score += min(
            len(
                requirements.required_domains
            )
            * 5,
            10,
        )

        return round(
            min(score, 100.0),
            2,
        )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    jd_agent = JDAgent()

    job_descriptions = [
        """
        Looking for a Senior Backend Engineer
        with 5+ years experience in Python,
        FastAPI, PostgreSQL, AWS, Docker,
        Kubernetes and Cloud Computing.
        """,
        """
        Hiring Data Scientist with minimum
        3 years experience in Python,
        TensorFlow, PyTorch, Spark and
        Machine Learning for FinTech.
        """,
        """
        Lead DevOps Engineer required.
        7-10 years experience with AWS,
        Kubernetes, Terraform, Linux,
        CI/CD and Cybersecurity.
        """,
    ]

    analyses = []

    print(
        "\n=== JOB ANALYSIS ===\n"
    )

    for jd in job_descriptions:

        result = (
            jd_agent
            .analyze_job_description(
                jd
            )
        )

        analyses.append(
            result
        )

        req = (
            result.job_requirements
        )

        print(
            f"Title: "
            f"{req.job_title}"
        )

        print(
            f"Seniority: "
            f"{req.seniority_level}"
        )

        print(
            f"Skills: "
            f"{req.required_skills}"
        )

        print(
            f"Domains: "
            f"{req.required_domains}"
        )

        print(
            f"Min Experience: "
            f"{req.minimum_experience}"
        )

        print(
            f"Max Experience: "
            f"{req.maximum_experience}"
        )

        print(
            f"Keywords: "
            f"{req.keywords[:10]}"
        )

        print(
            f"Confidence: "
            f"{result.analysis_confidence}"
        )

        print("-" * 60)

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        jd_agent.get_statistics(
            analyses
        )
    )
"""
skill_extractor.py

Production-quality skill extraction module for the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Extract structured technical, domain, and professional
skills from candidate profiles.

This module enriches candidate skills before:

- skill_score.py
- semantic_score.py
- feature_engineering.py

Features
--------
- Skill extraction from multiple profile sections
- Technical / Soft / Domain skill categorization
- Skill normalization
- Duplicate removal
- Phrase matching
- Regex extraction
- Batch processing
- Statistics generation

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
# Skill Dictionaries
# ---------------------------------------------------------------------

TECHNICAL_SKILLS = {
    "python",
    "java",
    "javascript",
    "typescript",
    "c++",
    "c#",
    "go",
    "rust",
    "sql",
    "postgresql",
    "mysql",
    "mongodb",
    "redis",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "linux",
    "git",
    "github",
    "fastapi",
    "flask",
    "django",
    "spring",
    "react",
    "angular",
    "node.js",
    "tensorflow",
    "pytorch",
    "machine learning",
    "deep learning",
    "data science",
    "nlp",
    "computer vision",
    "spark",
    "hadoop",
    "airflow",
    "tableau",
    "power bi",
}

SOFT_SKILLS = {
    "leadership",
    "communication",
    "teamwork",
    "problem solving",
    "critical thinking",
    "adaptability",
    "collaboration",
    "negotiation",
    "presentation",
    "mentoring",
    "stakeholder management",
    "time management",
    "decision making",
    "creativity",
    "conflict resolution",
}

DOMAIN_SKILLS = {
    "fintech",
    "healthcare",
    "banking",
    "insurance",
    "saas",
    "e-commerce",
    "cybersecurity",
    "cloud computing",
    "artificial intelligence",
    "machine learning",
    "data analytics",
    "blockchain",
    "telecommunications",
    "supply chain",
    "education technology",
    "hr tech",
    "retail",
    "automotive",
}

# ---------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------

SKILL_ALIASES = {
    "py": "python",
    "postgres": "postgresql",
    "postgresql database": "postgresql",
    "k8s": "kubernetes",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "nlp",
    "cv": "computer vision",
    "js": "javascript",
    "ts": "typescript",
    "aws cloud": "aws",
    "google cloud": "gcp",
}

# ---------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------


@dataclass(slots=True)
class SkillExtractionResult:
    """
    Result of skill extraction.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    extracted_skills : List[str]
        All normalized skills.

    technical_skills : List[str]
        Technical skills only.

    soft_skills : List[str]
        Soft skills only.

    domain_skills : List[str]
        Domain skills only.

    total_skills : int
        Total unique skills extracted.
    """

    candidate_id: str
    extracted_skills: List[str]
    technical_skills: List[str]
    soft_skills: List[str]
    domain_skills: List[str]
    total_skills: int


# ---------------------------------------------------------------------
# Skill Extractor
# ---------------------------------------------------------------------


class SkillExtractor:
    """
    Extract and categorize candidate skills.
    """

    def extract_skills(
        self,
        candidate: CandidateProfile,
    ) -> SkillExtractionResult:
        """
        Extract skills from a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        SkillExtractionResult
        """

        try:
            candidate_id = (
                self._get_candidate_id(
                    candidate
                )
            )

            text = self._build_text_corpus(
                candidate
            )

            extracted_skills = (
                self._extract_skill_matches(
                    text
                )
            )

            existing_skills = (
                self._extract_existing_skills(
                    candidate
                )
            )

            extracted_skills.update(
                existing_skills
            )

            normalized_skills = sorted(
                {
                    self._normalize_skill(
                        skill
                    )
                    for skill in extracted_skills
                    if skill
                }
            )

            technical = sorted(
                [
                    skill
                    for skill
                    in normalized_skills
                    if skill
                    in TECHNICAL_SKILLS
                ]
            )

            soft = sorted(
                [
                    skill
                    for skill
                    in normalized_skills
                    if skill
                    in SOFT_SKILLS
                ]
            )

            domain = sorted(
                [
                    skill
                    for skill
                    in normalized_skills
                    if skill
                    in DOMAIN_SKILLS
                ]
            )

            return SkillExtractionResult(
                candidate_id=candidate_id,
                extracted_skills=
                normalized_skills,
                technical_skills=
                technical,
                soft_skills=soft,
                domain_skills=
                domain,
                total_skills=len(
                    normalized_skills
                ),
            )

        except Exception as exc:
            logger.exception(
                "Skill extraction failed."
            )

            raise RuntimeError(
                "Failed to extract skills."
            ) from exc

    def extract_skills_batch(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[
        SkillExtractionResult
    ]:
        """
        Extract skills for multiple candidates.
        """

        logger.info(
            "Extracting skills from %s candidates.",
            len(candidates),
        )

        return [
            self.extract_skills(
                candidate
            )
            for candidate in candidates
        ]

    def rank_by_skill_count(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[
        SkillExtractionResult
    ]:
        """
        Rank candidates by total skill count.
        """

        results = (
            self.extract_skills_batch(
                candidates
            )
        )

        return sorted(
            results,
            key=lambda x:
            x.total_skills,
            reverse=True,
        )

    def get_statistics(
        self,
        results: List[
            SkillExtractionResult
        ],
    ) -> Dict[str, float]:
        """
        Generate extraction statistics.
        """

        if not results:
            return {
                "mean_skills": 0.0,
                "median_skills": 0.0,
                "max_skills": 0.0,
                "min_skills": 0.0,
                "std_skills": 0.0,
            }

        counts = [
            result.total_skills
            for result in results
        ]

        return {
            "mean_skills":
                round(mean(counts), 2),
            "median_skills":
                round(median(counts), 2),
            "max_skills":
                max(counts),
            "min_skills":
                min(counts),
            "std_skills":
                round(
                    float(
                        np.std(counts)
                    ),
                    2,
                ),
        }

    # -----------------------------------------------------------------
    # Extraction Logic
    # -----------------------------------------------------------------

    def _build_text_corpus(
        self,
        candidate: CandidateProfile,
    ) -> str:
        """
        Build searchable text corpus.
        """

        texts: List[str] = []

        profile = self._get_field(
            candidate,
            "profile",
            {},
        )

        texts.extend(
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
        )

        resume_text = self._get_field(
            candidate,
            "resume_text",
            "",
        )

        texts.append(
            str(resume_text)
        )

        history = self._get_field(
            candidate,
            "career_history",
            [],
        )

        for role in history:

            texts.append(
                str(
                    role.get(
                        "title",
                        "",
                    )
                )
            )

            texts.append(
                str(
                    role.get(
                        "description",
                        "",
                    )
                )
            )

        return " ".join(
            texts
        ).lower()

    def _extract_existing_skills(
        self,
        candidate: CandidateProfile,
    ) -> Set[str]:
        """
        Extract skills from skills section.
        """

        results: Set[str] = set()

        skills = self._get_field(
            candidate,
            "skills",
            [],
        )

        for skill in skills:

            if isinstance(
                skill,
                dict,
            ):
                name = skill.get(
                    "name",
                    "",
                )

            else:
                name = str(skill)

            normalized = (
                self._normalize_skill(
                    name
                )
            )

            if normalized:
                results.add(
                    normalized
                )

        return results

    def _extract_skill_matches(
        self,
        text: str,
    ) -> Set[str]:
        """
        Extract skills using phrase matching.
        """

        extracted: Set[str] = set()

        skill_pool = (
            TECHNICAL_SKILLS
            | SOFT_SKILLS
            | DOMAIN_SKILLS
            | set(
                SKILL_ALIASES.keys()
            )
        )

        for skill in skill_pool:

            pattern = (
                r"\b"
                + re.escape(skill)
                + r"\b"
            )

            if re.search(
                pattern,
                text,
                re.IGNORECASE,
            ):
                extracted.add(
                    self._normalize_skill(
                        skill
                    )
                )

        return extracted

    def _normalize_skill(
        self,
        skill: str,
    ) -> str:
        """
        Normalize skill names.
        """

        normalized = (
            str(skill)
            .strip()
            .lower()
        )

        return (
            SKILL_ALIASES.get(
                normalized,
                normalized,
            )
        )

    # -----------------------------------------------------------------
    # Utilities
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


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        {
            "candidate_id": "C001",
            "profile": {
                "headline":
                    "Senior Python Backend Engineer",
                "summary":
                    (
                        "Experienced Python, FastAPI "
                        "and AWS developer with "
                        "leadership and communication "
                        "skills."
                    ),
            },
            "resume_text":
                (
                    "Worked on machine learning "
                    "platforms and cloud computing."
                ),
            "career_history": [
                {
                    "title":
                        "Backend Engineer",
                    "description":
                        (
                            "Built APIs using "
                            "Python, PostgreSQL "
                            "and Docker."
                        ),
                }
            ],
            "skills": [
                {
                    "name":
                        "PYTHON"
                },
                {
                    "name":
                        "AWS"
                },
            ],
        },
        {
            "candidate_id": "C002",
            "profile": {
                "headline":
                    "FinTech Product Manager",
                "summary":
                    (
                        "Strong leadership, "
                        "stakeholder management "
                        "and communication."
                    ),
            },
        },
        {
            "candidate_id": "C003",
        },
    ]

    extractor = SkillExtractor()

    results = (
        extractor.rank_by_skill_count(
            candidates
        )
    )

    print(
        "\n=== SKILL EXTRACTION RESULTS ===\n"
    )

    for result in results:
        print(result)

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        extractor.get_statistics(
            results
        )
    )
"""
matching_agent.py

Purpose
-------
Match structured job requirements against structured candidate profiles
and generate recruiter-ready candidate matching results.

Repository Location
-------------------
agents/matching_agent.py

Pipeline
--------
Job Description
      ↓
jd_agent.py
      ↓
JobRequirements

Candidate Dataset
      ↓
candidate_parser.py
      ↓
feature_engineering.py
      ↓
skill_extractor.py
      ↓
candidate_agent.py
      ↓
CandidateProfileSummary

JobRequirements + CandidateProfileSummary
      ↓
MatchingAgent
      ↓
Candidate Match Results

Requirements
------------
- Python 3.11+
- Production-quality implementation
- Dataclasses with slots=True
- Type hints throughout
- Structured logging
- NumPy-based statistics
- No external APIs
- Deterministic behavior
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, List, Dict

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


# ---------------------------------------------------------------------
# Result Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class JobCandidateMatch:
    """Recruiter-facing candidate match result."""

    candidate_id: str
    candidate_name: str
    job_title: str

    match_score: float

    semantic_score: float
    skill_score: float
    experience_score: float
    behavior_score: float
    integrity_score: float

    matched_skills: List[str]
    missing_skills: List[str]
    matched_domains: List[str]

    strengths: List[str]
    weaknesses: List[str]

    recommendation: str


@dataclass(slots=True)
class MatchingResult:
    """Internal matching result."""

    match: JobCandidateMatch
    confidence_score: float


# ---------------------------------------------------------------------
# Matching Agent
# ---------------------------------------------------------------------


class MatchingAgent:
    """
    Match structured candidate profiles against structured
    job requirements.

    Produces recruiter-ready matching outputs.
    """

    DEFAULT_BEHAVIOR_SCORE = 70.0
    DEFAULT_INTEGRITY_SCORE = 70.0

    # Weighted blend
    WEIGHTS = {
        "semantic": 0.20,
        "skill": 0.40,
        "experience": 0.20,
        "behavior": 0.10,
        "integrity": 0.10,
    }

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def match_candidate(
        self,
        job_requirements: Any,
        candidate_profile: Any,
    ) -> MatchingResult:
        """
        Match a single candidate against job requirements.

        Parameters
        ----------
        job_requirements : Any
            JobRequirements instance.
        candidate_profile : Any
            CandidateProfileSummary instance.

        Returns
        -------
        MatchingResult
        """
        try:
            candidate_id = self._safe_attr(
                candidate_profile,
                "candidate_id",
                "unknown",
            )

            candidate_name = self._safe_attr(
                candidate_profile,
                "candidate_name",
                "",
            )

            job_title = self._safe_attr(
                job_requirements,
                "job_title",
                "Unknown Role",
            )

            required_skills = self._normalize_list(
                self._safe_attr(
                    job_requirements,
                    "required_skills",
                    [],
                )
            )

            preferred_skills = self._normalize_list(
                self._safe_attr(
                    job_requirements,
                    "preferred_skills",
                    [],
                )
            )

            jd_domains = self._normalize_list(
                self._safe_attr(
                    job_requirements,
                    "required_domains",
                    [],
                )
            )

            candidate_primary = self._normalize_list(
                self._safe_attr(
                    candidate_profile,
                    "primary_skills",
                    [],
                )
            )

            candidate_secondary = self._normalize_list(
                self._safe_attr(
                    candidate_profile,
                    "secondary_skills",
                    [],
                )
            )

            candidate_domains = self._normalize_list(
                self._safe_attr(
                    candidate_profile,
                    "domain_expertise",
                    [],
                )
            )

            candidate_skills = list(
                set(candidate_primary + candidate_secondary)
            )

            matched_skills = sorted(
                set(candidate_skills)
                & set(required_skills + preferred_skills)
            )

            missing_skills = sorted(
                set(required_skills) - set(candidate_skills)
            )

            matched_domains = sorted(
                set(candidate_domains)
                & set(jd_domains)
            )

            skill_score = self._calculate_skill_score(
                candidate_skills,
                required_skills,
                preferred_skills,
            )

            experience_score = self._calculate_experience_score(
                candidate_profile,
                job_requirements,
            )

            semantic_score = self._calculate_semantic_score(
                skill_score,
                experience_score,
                matched_domains,
                jd_domains,
            )

            behavior_score = self._extract_behavior_score(
                candidate_profile
            )

            integrity_score = self._extract_integrity_score(
                candidate_profile
            )

            final_score = (
                semantic_score * self.WEIGHTS["semantic"]
                + skill_score * self.WEIGHTS["skill"]
                + experience_score * self.WEIGHTS["experience"]
                + behavior_score * self.WEIGHTS["behavior"]
                + integrity_score * self.WEIGHTS["integrity"]
            )

            final_score = float(np.clip(final_score, 0.0, 100.0))

            strengths = self._generate_strengths(
                skill_score,
                experience_score,
                behavior_score,
                integrity_score,
                matched_domains,
            )

            weaknesses = self._generate_weaknesses(
                missing_skills,
                experience_score,
                integrity_score,
                jd_domains,
                matched_domains,
            )

            recommendation = self._generate_recommendation(
                final_score
            )

            confidence_score = self._calculate_confidence(
                required_skills=required_skills,
                candidate_skills=candidate_skills,
                jd_domains=jd_domains,
                candidate_domains=candidate_domains,
                skill_score=skill_score,
                experience_score=experience_score,
                semantic_score=semantic_score,
                )

            match = JobCandidateMatch(
                candidate_id=candidate_id,
                candidate_name=candidate_name,
                job_title=job_title,
                match_score=round(final_score, 2),
                semantic_score=round(semantic_score, 2),
                skill_score=round(skill_score, 2),
                experience_score=round(experience_score, 2),
                behavior_score=round(behavior_score, 2),
                integrity_score=round(integrity_score, 2),
                matched_skills=matched_skills,
                missing_skills=missing_skills,
                matched_domains=matched_domains,
                strengths=strengths,
                weaknesses=weaknesses,
                recommendation=recommendation,
            )

            return MatchingResult(
                match=match,
                confidence_score=round(confidence_score, 2),
            )

        except Exception as exc:
            logger.exception(
                "Failed matching candidate: %s",
                exc,
            )
            raise

    def match_candidates(
        self,
        job_requirements: Any,
        candidate_profiles: Iterable[Any],
    ) -> List[MatchingResult]:
        """
        Match multiple candidates.

        Parameters
        ----------
        job_requirements : Any
        candidate_profiles : Iterable[Any]

        Returns
        -------
        List[MatchingResult]
        """
        results: List[MatchingResult] = []

        for candidate in candidate_profiles:
            try:
                results.append(
                    self.match_candidate(
                        job_requirements,
                        candidate,
                    )
                )
            except Exception:
                logger.exception(
                    "Candidate matching failed."
                )

        return results

    def rank_matches(
        self,
        matches: Iterable[MatchingResult],
    ) -> List[MatchingResult]:
        """
        Rank match results.

        Parameters
        ----------
        matches : Iterable[MatchingResult]

        Returns
        -------
        List[MatchingResult]
        """
        return sorted(
            list(matches),
            key=lambda x: x.match.match_score,
            reverse=True,
        )

    def get_statistics(
        self,
        matches: Iterable[MatchingResult],
    ) -> Dict[str, float]:
        """
        Compute matching statistics.

        Parameters
        ----------
        matches : Iterable[MatchingResult]

        Returns
        -------
        Dict[str, float]
        """
        scores = np.array(
            [
                m.match.match_score
                for m in matches
            ],
            dtype=float,
        )

        if scores.size == 0:
            return {
                "mean_match_score": 0.0,
                "median_match_score": 0.0,
                "max_match_score": 0.0,
                "min_match_score": 0.0,
                "std_match_score": 0.0,
            }

        return {
            "mean_match_score": float(np.mean(scores)),
            "median_match_score": float(np.median(scores)),
            "max_match_score": float(np.max(scores)),
            "min_match_score": float(np.min(scores)),
            "std_match_score": float(np.std(scores)),
        }

    # -----------------------------------------------------------------
    # Internal Scoring
    # -----------------------------------------------------------------

    def _calculate_skill_score(
        self,
        candidate_skills: List[str],
        required_skills: List[str],
        preferred_skills: List[str],
    ) -> float:
        if not required_skills:
            return 75.0

        required_matches = len(
            set(candidate_skills)
            & set(required_skills)
        )

        preferred_matches = len(
            set(candidate_skills)
            & set(preferred_skills)
        )

        required_ratio = (
            required_matches / len(required_skills)
        )

        preferred_ratio = (
            preferred_matches / max(
                len(preferred_skills),
                1,
            )
        )

        score = (
            required_ratio * 85
            + preferred_ratio * 15
        )

        return float(np.clip(score, 0, 100))

    def _calculate_experience_score(
        self,
        candidate: Any,
        job: Any,
    ) -> float:
        candidate_exp = float(
            self._safe_attr(
                candidate,
                "years_of_experience",
                0,
            )
        )

        required_exp = float(
            self._safe_attr(
                job,
                "minimum_experience",
                0,
            )
        )

        if required_exp <= 0:
            return 80.0

        ratio = candidate_exp / required_exp

        if ratio >= 1.5:
            return 100.0

        if ratio >= 1.0:
            return 90.0 + ((ratio - 1) * 20)

        return ratio * 90.0

    def _calculate_semantic_score(
        self,
        skill_score: float,
        experience_score: float,
        matched_domains: List[str],
        required_domains: List[str],
    ) -> float:
        domain_score = 100.0

        if required_domains:
            domain_score = (
                len(matched_domains)
                / len(required_domains)
            ) * 100

        score = (
            skill_score * 0.5
            + experience_score * 0.3
            + domain_score * 0.2
        )

        return float(np.clip(score, 0, 100))

    def _extract_behavior_score(
        self,
        candidate: Any,
    ) -> float:
        value = self._safe_attr(
            candidate,
            "behavior_score",
            self.DEFAULT_BEHAVIOR_SCORE,
        )

        return float(
            np.clip(value, 0, 100)
        )

    def _extract_integrity_score(
        self,
        candidate: Any,
    ) -> float:
        value = self._safe_attr(
            candidate,
            "integrity_score",
            self.DEFAULT_INTEGRITY_SCORE,
        )

        return float(
            np.clip(value, 0, 100)
        )

    # -----------------------------------------------------------------
    # Explanations
    # -----------------------------------------------------------------

    def _generate_strengths(
        self,
        skill_score: float,
        experience_score: float,
        behavior_score: float,
        integrity_score: float,
        matched_domains: List[str],
    ) -> List[str]:
        strengths: List[str] = []

        if skill_score >= 80:
            strengths.append(
                "Strong skill alignment"
            )

        if experience_score >= 80:
            strengths.append(
                "Relevant experience"
            )

        if matched_domains:
            strengths.append(
                "Domain expertise"
            )

        if behavior_score >= 80:
            strengths.append(
                "High engagement indicators"
            )

        if integrity_score >= 80:
            strengths.append(
                "High integrity score"
            )

        return strengths

    def _generate_weaknesses(
        self,
        missing_skills: List[str],
        experience_score: float,
        integrity_score: float,
        required_domains: List[str],
        matched_domains: List[str],
    ) -> List[str]:
        weaknesses: List[str] = []

        if missing_skills:
            weaknesses.append(
                "Missing required skills"
            )

        if experience_score < 60:
            weaknesses.append(
                "Limited experience"
            )

        if required_domains and not matched_domains:
            weaknesses.append(
                "Domain mismatch"
            )

        if integrity_score < 60:
            weaknesses.append(
                "Low integrity indicators"
            )

        return weaknesses

    def _generate_recommendation(
        self,
        score: float,
    ) -> str:
        if score >= 90:
            return "Strong Match"

        if score >= 75:
            return "Good Match"

        if score >= 60:
            return "Moderate Match"

        return "Weak Match"

    def _calculate_confidence(
    self,
    required_skills: List[str],
    candidate_skills: List[str],
    jd_domains: List[str],
    candidate_domains: List[str],
    skill_score: float,
    experience_score: float,
    semantic_score: float,
    ) -> float:
    

        skill_overlap = 0.0

        if required_skills:
            skill_overlap = (
            len(
                set(required_skills)
                & set(candidate_skills)
            )
            / len(required_skills)
            ) * 100

        domain_overlap = 100.0

        if jd_domains:
            domain_overlap = (
            len(
                set(jd_domains)
                & set(candidate_domains)
            )
            / len(jd_domains)
            ) * 100

        confidence = (
        skill_overlap * 0.40
        + domain_overlap * 0.20
        + experience_score * 0.20
        + semantic_score * 0.20
        )

        return round(
        float(
            np.clip(confidence, 0, 100)
        ),
        2,
        )

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    @staticmethod
    def _safe_attr(
        obj: Any,
        attr: str,
        default: Any = None,
    ) -> Any:
        return getattr(obj, attr, default)

    @staticmethod
    def _normalize_list(
        values: Iterable[Any] | None,
    ) -> List[str]:
        if not values:
            return []

        return sorted(
            {
                str(v).strip().lower()
                for v in values
                if str(v).strip()
            }
        )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    @dataclass(slots=True)
    class JobRequirements:
        job_title: str
        required_skills: List[str]
        preferred_skills: List[str]
        required_domains: List[str]
        minimum_experience: int

    @dataclass(slots=True)
    class CandidateProfileSummary:
        candidate_id: str
        candidate_name: str
        years_of_experience: int
        primary_skills: List[str]
        secondary_skills: List[str]
        domain_expertise: List[str]
        behavior_score: float = 80.0
        integrity_score: float = 85.0

    job = JobRequirements(
        job_title="Senior Backend Engineer",
        required_skills=[
            "python",
            "fastapi",
            "aws",
            "postgresql",
        ],
        preferred_skills=[
            "docker",
            "kubernetes",
        ],
        required_domains=[
            "cloud computing",
        ],
        minimum_experience=5,
    )

    candidates = [
        CandidateProfileSummary(
            candidate_id="C001",
            candidate_name="Alice",
            years_of_experience=8,
            primary_skills=[
                "python",
                "fastapi",
                "aws",
                "postgresql",
            ],
            secondary_skills=[
                "docker",
            ],
            domain_expertise=[
                "cloud computing",
            ],
        ),
        CandidateProfileSummary(
            candidate_id="C002",
            candidate_name="Bob",
            years_of_experience=4,
            primary_skills=[
                "python",
                "flask",
            ],
            secondary_skills=[],
            domain_expertise=[
                "fintech",
            ],
            behavior_score=72,
            integrity_score=78,
        ),
        CandidateProfileSummary(
            candidate_id="C003",
            candidate_name="Charlie",
            years_of_experience=10,
            primary_skills=[
                "java",
                "spring",
            ],
            secondary_skills=[],
            domain_expertise=[
                "retail",
            ],
            behavior_score=65,
            integrity_score=70,
        ),
    ]

    agent = MatchingAgent()

    results = agent.match_candidates(
        job,
        candidates,
    )

    ranked = agent.rank_matches(results)

    print("\n=== MATCH RESULTS ===\n")

    for result in ranked:
        match = result.match

        print(
            f"Candidate: {match.candidate_name}"
        )
        print(
            f"Match Score: {match.match_score:.2f}"
        )
        print(
            f"Matched Skills: "
            f"{match.matched_skills}"
        )
        print(
            f"Missing Skills: "
            f"{match.missing_skills}"
        )
        print(
            f"Recommendation: "
            f"{match.recommendation}"
        )
        print(
            f"Confidence: "
            f"{result.confidence_score:.2f}"
        )
        print("-" * 60)

    print("\n=== STATISTICS ===\n")
    print(agent.get_statistics(ranked))
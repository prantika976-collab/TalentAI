"""
explanation_agent.py

TalentMatch AI Candidate Ranking System

Purpose:
    Generate recruiter-friendly explanations for candidate ranking decisions.

Pipeline:
    JD Agent
        ↓
    Candidate Agent
        ↓
    Matching Agent
        ↓
    Ranking Agent
        ↓
    Explanation Agent
        ↓
    Recruiter Report

Requirements:
    - Python 3.11+
    - Dataclasses with slots=True
    - Full type hints
    - Structured logging
    - NumPy statistics
    - Fully standalone
    - No external APIs
    - Rich docstrings
    - Batch processing support
    - Recruiter-readable outputs
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class CandidateExplanation:
    """
    Recruiter-facing explanation for a ranked candidate.
    """

    candidate_id: str
    candidate_name: str
    rank: int

    final_score: float
    confidence_score: float

    executive_summary: str

    strength_analysis: List[str]
    weakness_analysis: List[str]

    risk_level: str
    interview_recommendation: str


@dataclass(slots=True)
class ExplanationResult:
    """
    Container for generated candidate explanations.
    """

    explanations: List[CandidateExplanation]
    total_candidates: int
    average_score: float


# ---------------------------------------------------------------------------
# Explanation Agent
# ---------------------------------------------------------------------------


class ExplanationAgent:
    """
    Generates recruiter-friendly explanations from ranked candidates.

    Expected RankedCandidate structure:

    candidate_id: str
    candidate_name: str
    rank: int
    final_score: float
    confidence_score: float
    recommendation: str
    strengths: List[str]
    weaknesses: List[str]
    """

    STRENGTH_MAP: Dict[str, str] = {
        "strong skill alignment":
            "Skills closely match hiring requirements.",
        "relevant experience":
            "Experience level aligns with job expectations.",
        "domain expertise":
            "Candidate has relevant domain knowledge.",
        "cloud expertise":
            "Demonstrates strong cloud and infrastructure expertise.",
        "leadership experience":
            "Shows evidence of leadership and team ownership.",
        "high integrity score":
            "Profile demonstrates strong trust and reliability indicators.",
        "strong integrity":
            "Profile demonstrates strong trust and reliability indicators.",
        "behavior score":
            "Demonstrates positive engagement and professional behavior.",
        "technical expertise":
            "Possesses strong technical capabilities relevant to the role.",
    }

    WEAKNESS_MAP: Dict[str, str] = {
        "missing required skills":
            "Some required competencies are not demonstrated.",
        "limited experience":
            "Experience level may be below target range.",
        "domain mismatch":
            "Industry background differs from target domain.",
        "missing certifications":
            "Relevant certifications are not evident.",
        "minor certification gap":
            "Additional certifications could strengthen candidacy.",
        "missing kubernetes":
            "Container orchestration experience may be limited.",
        "low integrity":
            "Additional validation may be required.",
        "skill gaps":
            "Important skills appear underrepresented.",
    }

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def generate_explanation(
        self,
        ranked_candidate,
    ) -> CandidateExplanation:
        """
        Generate explanation for a single ranked candidate.

        Parameters
        ----------
        ranked_candidate:
            RankedCandidate object.

        Returns
        -------
        CandidateExplanation
        """
        try:
            score = float(
                getattr(
                    ranked_candidate,
                    "final_score",
                    0.0,
                )
            )

            confidence = float(
                getattr(
                    ranked_candidate,
                    "confidence_score",
                    0.0,
                )
            )

            strengths = list(
                getattr(
                    ranked_candidate,
                    "strengths",
                    [],
                )
            )

            weaknesses = list(
                getattr(
                    ranked_candidate,
                    "weaknesses",
                    [],
                )
            )

            explanation = CandidateExplanation(
                candidate_id=str(
                    getattr(
                        ranked_candidate,
                        "candidate_id",
                        "unknown",
                    )
                ),
                candidate_name=str(
                    getattr(
                        ranked_candidate,
                        "candidate_name",
                        "Unknown Candidate",
                    )
                ),
                rank=int(
                    getattr(
                        ranked_candidate,
                        "rank",
                        0,
                    )
                ),
                final_score=round(score, 2),
                confidence_score=round(
                    confidence,
                    2,
                ),
                executive_summary=self._generate_executive_summary(
                    score
                ),
                strength_analysis=self._analyze_strengths(
                    strengths
                ),
                weakness_analysis=self._analyze_weaknesses(
                    weaknesses
                ),
                risk_level=self._classify_risk(
                    score
                ),
                interview_recommendation=self._recommend_interview(
                    score
                ),
            )

            return explanation

        except Exception as exc:
            logger.exception(
                "Failed generating explanation: %s",
                exc,
            )
            raise

    def generate_explanations(
        self,
        ranked_candidates: List,
    ) -> ExplanationResult:
        """
        Generate explanations for multiple candidates.

        Parameters
        ----------
        ranked_candidates : List
            Ranked candidates.

        Returns
        -------
        ExplanationResult
        """
        explanations = [
            self.generate_explanation(
                candidate
            )
            for candidate in ranked_candidates
        ]

        average_score = (
            float(
                np.mean(
                    [
                        e.final_score
                        for e in explanations
                    ]
                )
            )
            if explanations
            else 0.0
        )

        return ExplanationResult(
            explanations=explanations,
            total_candidates=len(
                explanations
            ),
            average_score=round(
                average_score,
                2,
            ),
        )

    def get_statistics(
        self,
        explanations: List[
            CandidateExplanation
        ],
    ) -> Dict[str, float]:
        """
        Calculate explanation statistics.

        Parameters
        ----------
        explanations : List[CandidateExplanation]

        Returns
        -------
        Dict[str, float]
        """
        if not explanations:
            return {
                "mean_score": 0.0,
                "median_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "std_score": 0.0,
            }

        scores = np.asarray(
            [
                explanation.final_score
                for explanation in explanations
            ],
            dtype=float,
        )

        return {
            "mean_score": round(
                float(np.mean(scores)),
                2,
            ),
            "median_score": round(
                float(np.median(scores)),
                2,
            ),
            "max_score": round(
                float(np.max(scores)),
                2,
            ),
            "min_score": round(
                float(np.min(scores)),
                2,
            ),
            "std_score": round(
                float(np.std(scores)),
                2,
            ),
        }

    def generate_summary_report(
        self,
        explanations: List[
            CandidateExplanation
        ],
    ) -> str:
        """
        Generate recruiter summary report.

        Parameters
        ----------
        explanations : List[CandidateExplanation]

        Returns
        -------
        str
        """
        if not explanations:
            return (
                "No candidate explanations available."
            )

        sorted_candidates = sorted(
            explanations,
            key=lambda x: x.final_score,
            reverse=True,
        )

        top_count = min(
            3,
            len(sorted_candidates),
        )

        top_candidates = sorted_candidates[
            :top_count
        ]

        avg_score = float(
            np.mean(
                [
                    candidate.final_score
                    for candidate in top_candidates
                ]
            )
        )

        names = ", ".join(
            [
                candidate.candidate_name
                for candidate in top_candidates
            ]
        )

        report = (
            f"Top {top_count} candidates "
            f"({names}) demonstrate strong alignment "
            f"with role requirements. "
            f"The average score among leading "
            f"candidates is {avg_score:.1f}. "
            f"These applicants significantly "
            f"outperform the broader candidate pool "
            f"and should be prioritized for review."
        )

        return report

    # ---------------------------------------------------------------------
    # Internal Helpers
    # ---------------------------------------------------------------------

    def _generate_executive_summary(
        self,
        score: float,
    ) -> str:
        """
        Generate recruiter summary.
        """
        if score >= 90:
            return (
                "Candidate demonstrates exceptional "
                "alignment with role requirements "
                "and should be prioritized."
            )

        if score >= 75:
            return (
                "Candidate demonstrates strong "
                "alignment and is recommended "
                "for interview progression."
            )

        if score >= 60:
            return (
                "Candidate meets several key "
                "requirements but requires "
                "additional evaluation."
            )

        return (
            "Candidate currently shows limited "
            "alignment with role requirements."
        )

    def _classify_risk(
        self,
        score: float,
    ) -> str:
        """
        Determine recruiter risk level.
        """
        if score >= 90:
            return "Low Risk"

        if score >= 75:
            return "Moderate Risk"

        if score >= 60:
            return "Elevated Risk"

        return "High Risk"

    def _recommend_interview(
        self,
        score: float,
    ) -> str:
        """
        Generate interview recommendation.
        """
        if score >= 90:
            return "Fast-track interview"

        if score >= 75:
            return "Standard interview"

        if score >= 60:
            return "Additional screening"

        return "Hold for review"

    def _analyze_strengths(
        self,
        strengths: List[str],
    ) -> List[str]:
        """
        Convert raw strengths into recruiter language.
        """
        analysis: List[str] = []

        for strength in strengths:
            normalized = (
                str(strength)
                .strip()
                .lower()
            )

            analysis.append(
                self.STRENGTH_MAP.get(
                    normalized,
                    strength,
                )
            )

        return analysis

    def _analyze_weaknesses(
        self,
        weaknesses: List[str],
    ) -> List[str]:
        """
        Convert raw weaknesses into recruiter language.
        """
        analysis: List[str] = []

        for weakness in weaknesses:
            normalized = (
                str(weakness)
                .strip()
                .lower()
            )

            analysis.append(
                self.WEAKNESS_MAP.get(
                    normalized,
                    weakness,
                )
            )

        return analysis


# ---------------------------------------------------------------------------
# Demo Models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RankedCandidate:
    """
    Demo RankedCandidate model.

    Mirrors ranking_agent.py output.
    """

    candidate_id: str
    candidate_name: str
    rank: int
    final_score: float
    confidence_score: float
    recommendation: str
    strengths: List[str]
    weaknesses: List[str]


# ---------------------------------------------------------------------------
# Main Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    candidates = [
        RankedCandidate(
            candidate_id="C001",
            candidate_name="Alice Johnson",
            rank=1,
            final_score=95.4,
            confidence_score=92.0,
            recommendation="Strong Match",
            strengths=[
                "Strong skill alignment",
                "Cloud expertise",
                "Relevant experience",
            ],
            weaknesses=[
                "Minor certification gap",
            ],
        ),
        RankedCandidate(
            candidate_id="C002",
            candidate_name="Bob Smith",
            rank=2,
            final_score=84.6,
            confidence_score=88.0,
            recommendation="Good Match",
            strengths=[
                "Relevant experience",
                "Domain expertise",
            ],
            weaknesses=[
                "Missing Kubernetes",
            ],
        ),
        RankedCandidate(
            candidate_id="C003",
            candidate_name="Carol Davis",
            rank=3,
            final_score=69.3,
            confidence_score=76.0,
            recommendation="Moderate Match",
            strengths=[
                "Strong integrity",
            ],
            weaknesses=[
                "Limited experience",
            ],
        ),
        RankedCandidate(
            candidate_id="C004",
            candidate_name="David Wilson",
            rank=4,
            final_score=52.1,
            confidence_score=61.0,
            recommendation="Weak Match",
            strengths=[
                "Behavior score",
            ],
            weaknesses=[
                "Domain mismatch",
                "Missing required skills",
            ],
        ),
    ]

    agent = ExplanationAgent()

    result = agent.generate_explanations(
        candidates
    )

    print("\n=== EXPLANATIONS ===\n")

    for explanation in result.explanations:

        print(
            f"Rank: {explanation.rank}"
        )
        print(
            f"Candidate: {explanation.candidate_name}"
        )
        print(
            f"Risk Level: {explanation.risk_level}"
        )
        print(
            "Interview Recommendation: "
            f"{explanation.interview_recommendation}"
        )
        print(
            f"Executive Summary: "
            f"{explanation.executive_summary}"
        )

        print("\nStrength Analysis:")
        for item in explanation.strength_analysis:
            print(f"- {item}")

        print("\nWeakness Analysis:")
        for item in explanation.weakness_analysis:
            print(f"- {item}")

        print("\n" + "=" * 60 + "\n")

    print("\n=== SUMMARY REPORT ===\n")
    print(
        agent.generate_summary_report(
            result.explanations
        )
    )

    print("\n=== STATISTICS ===\n")
    print(
        agent.get_statistics(
            result.explanations
        )
    )
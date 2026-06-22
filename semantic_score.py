"""
semantic_score.py

Production-quality semantic scoring module for the
Redrob AI Candidate Ranking System.

Purpose
-------
This module evaluates ONLY semantic relevance between:

    Candidate Profile
            ↕
      Job Description

It does NOT evaluate:

- Skills fit
- Experience fit
- Behavioral signals
- Reliability
- Recruiter engagement
- Integrity metrics

Those are handled by downstream ranking modules.

Pipeline
--------
Candidate
    ↓
Candidate Embedding
    ↓
Semantic Similarity
    ↓
Semantic Score (0-100)
    ↓
Ranking

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

try:
    from candidate_parser import CandidateProfile
except ImportError:
    CandidateProfile = dict

from embedding_generator import EmbeddingGenerator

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
# Data Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class SemanticScoreResult:
    """
    Semantic scoring result.

    Attributes
    ----------
    candidate_id : str

    similarity_score : float
        Raw cosine similarity in range [0, 1].

    semantic_score : float
        Recruiter-friendly normalized score
        in range [0, 100].
    """

    candidate_id: str
    similarity_score: float
    semantic_score: float


# ---------------------------------------------------------------------
# Semantic Scorer
# ---------------------------------------------------------------------


class SemanticScorer:
    """
    Computes semantic relevance scores.

    Converts embedding similarity into a
    recruiter-friendly score.
    """

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
    ) -> None:
        """
        Initialize scorer.

        Parameters
        ----------
        embedding_generator : EmbeddingGenerator
        """
        self.embedding_generator = (
            embedding_generator
        )

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def score_candidate(
        self,
        candidate: CandidateProfile,
        job_description: str,
    ) -> SemanticScoreResult:
        """
        Score a single candidate.

        Parameters
        ----------
        candidate : CandidateProfile

        job_description : str

        Returns
        -------
        SemanticScoreResult
        """
        try:
            candidate_embedding = (
                self.embedding_generator
                .generate_candidate_embedding(
                    candidate
                )
            )

            job_embedding = (
                self.embedding_generator
                .generate_job_embedding(
                    job_description
                )
            )

            similarity = (
                self.embedding_generator
                .compute_similarity(
                    candidate_embedding,
                    job_embedding,
                )
            )

            semantic_score = (
                self.similarity_to_score(
                    similarity
                )
            )

            return SemanticScoreResult(
                candidate_id=self._get_candidate_id(
                    candidate
                ),
                similarity_score=similarity,
                semantic_score=semantic_score,
            )

        except Exception as exc:
            logger.exception(
                "Candidate scoring failed."
            )
            raise RuntimeError(
                "Unable to score candidate."
            ) from exc

    def score_candidates(
        self,
        candidates: List[CandidateProfile],
        job_description: str,
    ) -> List[SemanticScoreResult]:
        """
        Batch score candidates.

        Optimized for hundreds of candidates.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        job_description : str

        Returns
        -------
        List[SemanticScoreResult]
        """
        try:
            logger.info(
                "Scoring %s candidates.",
                len(candidates),
            )

            job_embedding = (
                self.embedding_generator
                .generate_job_embedding(
                    job_description
                )
            )
            
            print("\n=== TEXT GENERATED FOR SEMANTIC SCORING ===")

            for candidate in candidates:
                text = self.embedding_generator._candidate_to_text(
        candidate
    )

                print(
        candidate.get("candidate_id"),
        "\n",
        text[:500],
        "\n"
    )

            candidate_embeddings = (
                self.embedding_generator
                .generate_candidate_embeddings(
                    candidates
                )
            )

            print("\n=== RAW SIMILARITIES ===")

            for candidate, emb in zip(
                candidates,
                candidate_embeddings,
            ):
                sim = emb @ job_embedding

                print(
                    candidate["candidate_id"],
                    sim
                )
                
            similarities = (
                candidate_embeddings
                @ job_embedding
            )

            similarities = (
                similarities + 1.0
                ) / 2.0        
    
            similarities = np.clip(
                similarities,
                0.0,
                1.0,
            )

            results = []

            for candidate, similarity in zip(
                candidates,
                similarities,
            ):
                results.append(
                    SemanticScoreResult(
                        candidate_id=(
                            self._get_candidate_id(
                                candidate
                            )
                        ),
                        similarity_score=float(
                            similarity
                        ),
                        semantic_score=(
                            self.similarity_to_score(
                                float(
                                    similarity
                                )
                            )
                        ),
                    )
                )

            return results

        except Exception as exc:
            logger.exception(
                "Batch semantic scoring failed."
            )
            raise RuntimeError(
                "Unable to score candidates."
            ) from exc

    def rank_candidates(
        self,
        candidates: List[CandidateProfile],
        job_description: str,
    ) -> List[SemanticScoreResult]:
        """
        Rank candidates by semantic score.

        Parameters
        ----------
        candidates : List[CandidateProfile]

        job_description : str

        Returns
        -------
        List[SemanticScoreResult]
        """
        try:
            results = self.score_candidates(
                candidates,
                job_description,
            )

            return sorted(
                results,
                key=lambda result:
                result.semantic_score,
                reverse=True,
            )

        except Exception as exc:
            logger.exception(
                "Ranking failed."
            )
            raise RuntimeError(
                "Unable to rank candidates."
            ) from exc

    def similarity_to_score(
        self,
        similarity: float,
    ) -> float:
        similarity = np.clip(
            similarity,
        0.0,
        1.0,
        )

        return round(
        similarity * 100,
        2,
        )

    def get_score_statistics(
        self,
        results: List[
            SemanticScoreResult
        ],
    ) -> Dict[str, float]:
        """
        Compute score statistics.

        Parameters
        ----------
        results :
            List[SemanticScoreResult]

        Returns
        -------
        Dict[str, float]
        """
        if not results:
            return {
                "mean_score": 0.0,
                "median_score": 0.0,
                "max_score": 0.0,
                "min_score": 0.0,
                "std_score": 0.0,
            }

        scores = np.array(
            [
                result.semantic_score
                for result in results
            ],
            dtype=np.float32,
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

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _get_candidate_id(
        candidate: CandidateProfile,
    ) -> str:
        """
        Safely extract candidate ID.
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
    try:
        embedding_generator = (
            EmbeddingGenerator()
        )

        scorer = SemanticScorer(
            embedding_generator
        )

        candidates = [
            {
                "candidate_id":
                    "CAND_001",
                "candidate_document": """
                Senior Python Backend Engineer
                FastAPI AWS Docker Kubernetes
                Distributed Systems
                """,
            },
            {
                "candidate_id":
                    "CAND_002",
                "candidate_document": """
                Data Scientist
                Machine Learning NLP
                Deep Learning
                """,
            },
            {
                "candidate_id":
                    "CAND_003",
                "candidate_document": """
                Frontend Developer
                React TypeScript NextJS
                """,
            },
        ]

        job_description = """
        Looking for a Senior Backend Engineer
        experienced in Python, FastAPI,
        AWS, Docker and scalable APIs.
        """

        ranked_results = (
            scorer.rank_candidates(
                candidates,
                job_description,
            )
        )

        print(
            "\nSemantic Ranking Results\n"
        )

        for rank, result in enumerate(
            ranked_results,
            start=1,
        ):
            print(
                f"{rank}. "
                f"{result.candidate_id}"
                f" | Similarity="
                f"{result.similarity_score:.4f}"
                f" | Score="
                f"{result.semantic_score:.2f}"
            )

        print(
            "\nStatistics\n"
        )

        print(
            scorer.get_score_statistics(
                ranked_results
            )
        )

    except Exception as exc:
        logger.exception(
            "Example execution failed."
        )
        print(exc)
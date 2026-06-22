"""
semantic_search.py

Production-quality semantic retrieval module for the
Redrob AI Candidate Ranking System.

Pipeline
--------
Job Description
    ↓
Job Embedding
    ↓
Semantic Search
    ↓
Top-K Candidates
    ↓
Scoring Engine
    ↓
Final Ranking

Responsibilities
----------------
- Store candidate embedding index
- Fast semantic retrieval
- Multi-job retrieval
- Similarity matrix generation
- Index persistence
- Retrieval statistics

Performance
-----------
Designed for ~100,000 candidate embeddings using:

- NumPy vectorized operations
- Matrix multiplication
- Normalized embeddings
- Memory-efficient indexing

Dependencies
------------
numpy

Optional:
embedding_generator.py

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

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
# Search Result
# ---------------------------------------------------------------------


@dataclass(slots=True)
class SearchResult:
    """
    Semantic retrieval result.

    Attributes
    ----------
    candidate_id : str

    similarity_score : float

    rank : int
    """

    candidate_id: str
    similarity_score: float
    rank: int


# ---------------------------------------------------------------------
# Semantic Search
# ---------------------------------------------------------------------


class SemanticSearch:
    """
    High-performance semantic retrieval engine.

    Stores candidate embeddings and retrieves
    candidates most semantically similar to
    a given job embedding.
    """

    def __init__(
        self,
        candidate_ids: List[str],
        candidate_embeddings: np.ndarray,
    ) -> None:
        """
        Initialize semantic search index.

        Parameters
        ----------
        candidate_ids : List[str]

        candidate_embeddings : np.ndarray
            Shape:
            (num_candidates, embedding_dim)
        """
        self._validate_inputs(
            candidate_ids,
            candidate_embeddings,
        )

        self.candidate_ids = np.asarray(
            candidate_ids,
            dtype=object,
        )

        self.candidate_embeddings = (
            self._normalize_embeddings(
                candidate_embeddings
            )
        )

        logger.info(
            "SemanticSearch initialized with "
            "%s candidates.",
            len(self.candidate_ids),
        )

    # -----------------------------------------------------------------
    # Public Retrieval Methods
    # -----------------------------------------------------------------

    def search(
        self,
        job_embedding: np.ndarray,
        top_k: int = 500,
        min_similarity: float = 0.0,
        max_results: int | None = None,
    ) -> List[SearchResult]:
        """
        Retrieve top matching candidates.

        Parameters
        ----------
        job_embedding : np.ndarray

        top_k : int
            Number of candidates to retrieve.

        min_similarity : float
            Similarity threshold.

        max_results : int | None
            Optional cap after filtering.

        Returns
        -------
        List[SearchResult]
        """
        try:
            similarities = self._compute_similarity(
                job_embedding
            )

            candidate_count = len(
                similarities
            )

            top_k = min(
                top_k,
                candidate_count,
            )

            top_indices = np.argpartition(
                similarities,
                -top_k,
            )[-top_k:]

            top_indices = top_indices[
                np.argsort(
                    similarities[
                        top_indices
                    ]
                )[::-1]
            ]

            results: List[
                SearchResult
            ] = []

            rank = 1

            for idx in top_indices:
                score = float(
                    similarities[idx]
                )

                if score < min_similarity:
                    continue

                results.append(
                    SearchResult(
                        candidate_id=str(
                            self.candidate_ids[
                                idx
                            ]
                        ),
                        similarity_score=score,
                        rank=rank,
                    )
                )

                rank += 1

                if (
                    max_results
                    and len(results)
                    >= max_results
                ):
                    break

            return results

        except Exception as exc:
            logger.exception(
                "Search failed."
            )
            raise RuntimeError(
                "Semantic retrieval failed."
            ) from exc

    def search_multiple_jobs(
        self,
        job_embeddings: np.ndarray,
        top_k: int = 500,
        min_similarity: float = 0.0,
    ) -> List[List[SearchResult]]:
        """
        Retrieve candidates for multiple jobs.

        Parameters
        ----------
        job_embeddings : np.ndarray

            Shape:
            (num_jobs, embedding_dim)

        top_k : int

        min_similarity : float

        Returns
        -------
        List[List[SearchResult]]
        """
        similarity_matrix = (
            self.compute_similarity_matrix(
                job_embeddings
            )
        )

        results = []

        for row in similarity_matrix:
            results.append(
                self._build_results_from_scores(
                    row,
                    top_k,
                    min_similarity,
                )
            )

        return results

    def compute_similarity_matrix(
        self,
        job_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Compute similarity matrix.

        Shape
        -----
        (num_jobs, num_candidates)

        Parameters
        ----------
        job_embeddings : np.ndarray

        Returns
        -------
        np.ndarray
        """
        try:
            normalized_jobs = (
                self._normalize_embeddings(
                    job_embeddings
                )
            )

            similarity_matrix = (
                normalized_jobs
                @ self.candidate_embeddings.T
            )

            similarity_matrix = (
                similarity_matrix + 1.0
            ) / 2.0

            return np.clip(
                similarity_matrix,
                0.0,
                1.0,
            )

        except Exception as exc:
            logger.exception(
                "Failed computing similarity matrix."
            )
            raise RuntimeError(
                "Similarity matrix generation failed."
            ) from exc

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    def save_index(
        self,
        filepath: str,
    ) -> None:
        """
        Save semantic index.

        Parameters
        ----------
        filepath : str
        """
        try:
            path = Path(filepath)
            
            if path.suffix != ".npz":
                path = path.with_suffix(".npz")

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.savez_compressed(
                path,
                candidate_ids=self.candidate_ids,
                candidate_embeddings=(
                    self.candidate_embeddings
                ),
            )

            logger.info(
                "Index saved to %s",
                filepath,
            )

        except Exception as exc:
            logger.exception(
                "Index save failed."
            )
            raise RuntimeError(
                "Unable to save index."
            ) from exc

    @classmethod
    def load_index(
        cls,
        filepath: str,
    ) -> "SemanticSearch":
        """
        Load saved semantic index.

        Parameters
        ----------
        filepath : str

        Returns
        -------
        SemanticSearch
        """
        try:

            path = Path(filepath)

            if path.suffix != ".npz":
                path = path.with_suffix(".npz")

            data = np.load(
                path,
                allow_pickle=True,
            )

            candidate_ids = data[
                "candidate_ids"
            ].tolist()

            candidate_embeddings = data[
                "candidate_embeddings"
            ]

            logger.info(
                "Loaded semantic index."
            )

            return cls(
                candidate_ids,
                candidate_embeddings,
            )

        except Exception as exc:
            logger.exception(
                "Index load failed."
            )
            raise RuntimeError(
                "Unable to load index."
            ) from exc

    # -----------------------------------------------------------------
    # Statistics
    # -----------------------------------------------------------------

    def get_index_stats(
        self,
    ) -> Dict[str, float]:
        """
        Retrieve index statistics.

        Returns
        -------
        Dict[str, float]
        """
        memory_mb = self.candidate_embeddings.nbytes / (1024**2)

        return {
            "total_candidates":
                int(
                    len(
                        self.candidate_ids
                    )
                ),
            "embedding_dimension":
                int(
                    self.candidate_embeddings.shape[
                        1
                    ]
                ),
            "memory_usage_mb":
                round(
                    memory_mb,
                    2,
                ),
        }

    # -----------------------------------------------------------------
    # Internal Methods
    # -----------------------------------------------------------------

    def _compute_similarity(
        self,
        job_embedding: np.ndarray,
    ) -> np.ndarray:
        """
        Compute vectorized similarity.

        Parameters
        ----------
        job_embedding : np.ndarray

        Returns
        -------
        np.ndarray
        """
        job_embedding = (
            self._normalize_embeddings(
                job_embedding.reshape(
                    1,
                    -1,
                )
            )
        )

        similarities = (
            self.candidate_embeddings
            @ job_embedding.T
        ).flatten()

        similarities = (
            similarities + 1.0
        ) / 2.0

        return np.clip(
            similarities,
            0.0,
            1.0,
        )

    def _build_results_from_scores(
        self,
        similarities: np.ndarray,
        top_k: int,
        min_similarity: float,
    ) -> List[SearchResult]:
        """
        Convert similarity scores into
        SearchResult objects.
        """
        top_k = min(
            top_k,
            len(similarities),
        )

        indices = np.argpartition(
            similarities,
            -top_k,
        )[-top_k:]

        indices = indices[
            np.argsort(
                similarities[
                    indices
                ]
            )[::-1]
        ]

        results = []

        rank = 1

        for idx in indices:
            score = float(
                similarities[idx]
            )

            if score < min_similarity:
                continue

            results.append(
                SearchResult(
                    candidate_id=str(
                        self.candidate_ids[
                            idx
                        ]
                    ),
                    similarity_score=score,
                    rank=rank,
                )
            )

            rank += 1

        return results

    @staticmethod
    def _normalize_embeddings(
        embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Normalize embeddings to unit vectors.
        """
        embeddings = embeddings.astype(
            np.float32
        )

        norms = np.linalg.norm(
            embeddings,
            axis=1,
            keepdims=True,
        )

        norms = np.maximum(
            norms,
            1e-12,
        )

        return embeddings / norms

    @staticmethod
    def _validate_inputs(
        candidate_ids: List[str],
        candidate_embeddings: np.ndarray,
    ) -> None:
        """
        Validate index inputs.
        """
        if (
            len(candidate_ids)
            != candidate_embeddings.shape[
                0
            ]
        ):
            raise ValueError(
                "Candidate ID count and "
                "embedding count mismatch."
            )

        if (
            candidate_embeddings.ndim
            != 2
        ):
            raise ValueError(
                "Embeddings must be 2D."
            )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------


if __name__ == "__main__":
    try:
        from embedding_generator import (
            EmbeddingGenerator,
        )

        embedding_generator = (
            EmbeddingGenerator()
        )

        candidate_ids = [
            "CAND_001",
            "CAND_002",
            "CAND_003",
        ]

        candidate_texts = [
            "Senior Python Backend Engineer with FastAPI and AWS experience",
            "Data Scientist skilled in Machine Learning and NLP",
            "Frontend React Developer with TypeScript expertise",
        ]

        candidate_embeddings = (
            embedding_generator.model.encode(
                candidate_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        )

        search_engine = SemanticSearch(
            candidate_ids,
            candidate_embeddings,
        )

        job_embedding = (
            embedding_generator.generate_job_embedding(
                """
                Looking for a Python Backend
                Engineer experienced in
                FastAPI, AWS, APIs and
                distributed systems.
                """
            )
        )

        results = search_engine.search(
            job_embedding,
            top_k=3,
        )

        print("\nTop Candidates\n")

        for result in results:
            print(
                f"Rank {result.rank} | "
                f"{result.candidate_id} | "
                f"Similarity: "
                f"{result.similarity_score:.4f}"
            )

        print(
            "\nIndex Statistics:"
        )
        print(
            search_engine.get_index_stats()
        )

    except Exception as exc:
        logger.exception(
            "Example execution failed."
        )
        print(exc)
"""
retrieval_service.py

Service layer responsible for candidate retrieval in the
TalentMatch AI Candidate Ranking System.

Purpose
-------
Acts as the orchestration layer between:

- embedding_generator.py
- vector_store.py
- semantic_search.py

and

- ranking_service.py

Responsibilities
----------------
- Candidate indexing
- Candidate retrieval
- Similar candidate discovery
- Embedding management
- Retrieval statistics

Author
------
Senior AI Backend Engineer
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from embedding_generator import EmbeddingGenerator
except ImportError:
    try:
        from app.embeddings.embedding_generator import (
            EmbeddingGenerator,
        )
    except ImportError:
        EmbeddingGenerator = None

try:
    from vector_store import VectorStore
except ImportError:
    try:
        from app.embeddings.vector_store import (
            VectorStore,
        )
    except ImportError:
        VectorStore = None

try:
    from semantic_search import SemanticSearch
except ImportError:
    try:
        from app.search.semantic_search import (
            SemanticSearch,
        )
    except ImportError:
        SemanticSearch = None


# ---------------------------------------------------------------------
# Logging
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
# Result Models
# ---------------------------------------------------------------------


@dataclass(slots=True)
class RetrievalResult:
    """
    Candidate retrieval result.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    similarity_score : float
        Cosine similarity score.

    metadata : Dict[str, Any]
        Candidate metadata.
    """

    candidate_id: str
    similarity_score: float
    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


# ---------------------------------------------------------------------
# Retrieval Service
# ---------------------------------------------------------------------


class RetrievalService:
    """
    Service layer responsible for
    indexing and retrieving candidates.
    """

    def __init__(
        self,
        semantic_search: Optional[
            SemanticSearch
        ] = None,
        vector_store: Optional[
            VectorStore
        ] = None,
        embedding_generator: Optional[
            EmbeddingGenerator
        ] = None,
    ) -> None:
        """
        Initialize RetrievalService.

        Parameters
        ----------
        semantic_search : Optional[SemanticSearch]

        vector_store : Optional[VectorStore]

        embedding_generator :
            Optional[EmbeddingGenerator]
        """

        self.semantic_search = (
            semantic_search
        )

        self.vector_store = (
            vector_store
            if vector_store
            else self._create_vector_store()
        )

        self.embedding_generator = (
            embedding_generator
            if embedding_generator
            else self._create_embedding_generator()
        )

        logger.info(
            "RetrievalService initialized."
        )

    # -----------------------------------------------------------------
    # Public APIs
    # -----------------------------------------------------------------

    def retrieve_candidates(
        self,
        query: str,
        top_k: int = 100,
    ) -> List[RetrievalResult]:
        """
        Retrieve candidates matching a query.

        Parameters
        ----------
        query : str

        top_k : int

        Returns
        -------
        List[RetrievalResult]
        """

        try:
            if not query.strip():
                raise ValueError(
                    "Query cannot be empty."
                )

            logger.info(
                "Retrieving candidates "
                "for query."
            )

            query_embedding = (
                self.embedding_generator
                .generate_job_embedding(
                    query
                )
            )

            results = (
                self.vector_store.search(
                    query_embedding=
                    query_embedding,
                    top_k=top_k,
                )
            )

            retrieval_results = [
                RetrievalResult(
                    candidate_id=
                    result[
                        "candidate_id"
                    ],
                    similarity_score=
                    float(
                        result[
                            "similarity_score"
                        ]
                    ),
                    metadata=
                    result.get(
                        "metadata",
                        {},
                    ),
                )
                for result in results
            ]

            return retrieval_results

        except Exception as exc:
            logger.exception(
                "Candidate retrieval "
                "failed."
            )

            raise RuntimeError(
                "Failed to retrieve "
                "candidates."
            ) from exc

    def retrieve_candidate_by_id(
        self,
        candidate_id: str,
    ) -> Optional[
        Dict[str, Any]
    ]:
        """
        Retrieve candidate metadata.

        Parameters
        ----------
        candidate_id : str

        Returns
        -------
        Optional[Dict[str, Any]]
        """

        try:
            return (
                self.vector_store
                .get_candidate(
                    candidate_id
                )
            )

        except Exception as exc:
            logger.exception(
                "Candidate lookup failed."
            )

            raise RuntimeError(
                "Failed to retrieve "
                "candidate."
            ) from exc

    def retrieve_similar_candidates(
        self,
        candidate_id: str,
        top_k: int = 20,
    ) -> List[RetrievalResult]:
        """
        Retrieve candidates similar
        to a target candidate.

        Parameters
        ----------
        candidate_id : str

        top_k : int

        Returns
        -------
        List[RetrievalResult]
        """

        try:
            candidate_record = (
                self.vector_store
                .get_candidate(
                    candidate_id
                )
            )

            if (
                candidate_record
                is None
            ):
                raise ValueError(
                    f"Candidate "
                    f"'{candidate_id}' "
                    f"not found."
                )

            embedding = (
                candidate_record[
                    "embedding"
                ]
            )

            results = (
                self.vector_store.search(
                    query_embedding=
                    embedding,
                    top_k=
                    top_k + 1,
                )
            )

            filtered = []

            for result in results:

                if (
                    result[
                        "candidate_id"
                    ]
                    == candidate_id
                ):
                    continue

                filtered.append(
                    RetrievalResult(
                        candidate_id=
                        result[
                            "candidate_id"
                        ],
                        similarity_score=
                        float(
                            result[
                                "similarity_score"
                            ]
                        ),
                        metadata=
                        result.get(
                            "metadata",
                            {},
                        ),
                    )
                )

            return filtered[:top_k]

        except Exception as exc:
            logger.exception(
                "Similar candidate "
                "retrieval failed."
            )

            raise RuntimeError(
                "Failed to retrieve "
                "similar candidates."
            ) from exc

    def index_candidates(
        self,
        candidates:
        List[Any],
    ) -> int:
        """
        Index candidates.

        Parameters
        ----------
        candidates : List[Any]

        Returns
        -------
        int
            Number indexed.
        """

        try:
            if not candidates:
                return 0

            logger.info(
                "Indexing %s candidates.",
                len(candidates),
            )

            indexed = 0

            for candidate in candidates:

                try:
                    candidate_id = (
                        self._extract_candidate_id(
                            candidate
                        )
                    )

                    embedding = (
                        self
                        ._generate_candidate_embedding(
                            candidate
                        )
                    )

                    metadata = (
                        self
                        ._extract_metadata(
                            candidate
                        )
                    )

                    self.vector_store.add_candidate(
                        candidate_id=
                        candidate_id,
                        embedding=
                        embedding,
                        metadata=
                        metadata,
                    )

                    indexed += 1

                except Exception:
                    logger.exception(
                        "Failed to index "
                        "candidate."
                    )

            logger.info(
                "%s candidates indexed.",
                indexed,
            )

            return indexed

        except Exception as exc:
            logger.exception(
                "Indexing failed."
            )

            raise RuntimeError(
                "Failed to index "
                "candidates."
            ) from exc

    def get_retrieval_statistics(
        self,
    ) -> Dict[str, Any]:
        """
        Return retrieval statistics.

        Returns
        -------
        Dict[str, Any]
        """

        try:
            stats = (
                self.vector_store
                .get_statistics()
            )

            return {
                "total_candidates":
                stats.get(
                    "total_vectors",
                    0,
                ),
                "embedding_dimension":
                stats.get(
                    "embedding_dimension",
                    0,
                ),
                "memory_usage_mb":
                stats.get(
                    "memory_usage_mb",
                    0.0,
                ),
                "indexed_candidates":
                stats.get(
                    "total_vectors",
                    0,
                ),
            }

        except Exception as exc:
            logger.exception(
                "Statistics generation "
                "failed."
            )

            raise RuntimeError(
                "Failed to compute "
                "retrieval statistics."
            ) from exc

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _extract_candidate_id(
        candidate: Any,
    ) -> str:
        """
        Extract candidate id.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return str(
                candidate.get(
                    "candidate_id",
                    "",
                )
            )

        return str(
            getattr(
                candidate,
                "candidate_id",
                "",
            )
        )

    @staticmethod
    def _extract_metadata(
        candidate: Any,
    ) -> Dict[str, Any]:
        """
        Extract metadata.
        """

        if isinstance(
            candidate,
            dict,
        ):
            return dict(candidate)

        return (
            candidate.__dict__
            if hasattr(
                candidate,
                "__dict__",
            )
            else {}
        )

    def _generate_candidate_embedding(
        self,
        candidate: Any,
    ) -> np.ndarray:
        """
        Generate embedding for candidate.
        """

        try:
            if hasattr(
                self.embedding_generator,
                "generate_candidate_embedding",
            ):
                return (
                    self.embedding_generator
                    .generate_candidate_embedding(
                        candidate
                    )
                )

            raise AttributeError(
                "EmbeddingGenerator "
                "missing "
                "'generate_candidate_embedding'."
            )

        except Exception as exc:
            raise RuntimeError(
                "Embedding generation "
                "failed."
            ) from exc

    @staticmethod
    def _create_vector_store() -> VectorStore:
        """
        Create VectorStore.
        """

        if VectorStore is None:
            raise ImportError(
                "VectorStore could "
                "not be imported."
            )

        return VectorStore()

    @staticmethod
    def _create_embedding_generator(
    ) -> EmbeddingGenerator:
        """
        Create EmbeddingGenerator.
        """

        if (
            EmbeddingGenerator
            is None
        ):
            raise ImportError(
                "EmbeddingGenerator "
                "could not be imported."
            )

        return EmbeddingGenerator()


# ---------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------

if __name__ == "__main__":

    class MockEmbeddingGenerator:
        """
        Mock embedding generator.
        """

        def generate_job_embedding(
            self,
            text: str,
        ) -> np.ndarray:

            rng = abs(
                hash(text)
            ) % 1000

            return np.array(
                [
                    rng,
                    rng + 1,
                    rng + 2,
                ],
                dtype=float,
            )

        def generate_candidate_embedding(
            self,
            candidate: Dict[
                str,
                Any,
            ],
        ) -> np.ndarray:

            cid = (
                candidate[
                    "candidate_id"
                ]
            )

            return (
                self
                .generate_job_embedding(
                    cid
                )
            )

    class MockVectorStore:
        """
        Minimal vector store demo.
        """

        def __init__(
            self,
        ) -> None:
            self.records = {}

        def add_candidate(
            self,
            candidate_id,
            embedding,
            metadata=None,
        ):
            self.records[
                candidate_id
            ] = {
                "embedding":
                embedding,
                "metadata":
                metadata or {},
            }

        def get_candidate(
            self,
            candidate_id,
        ):
            record = (
                self.records.get(
                    candidate_id
                )
            )

            if not record:
                return None

            return {
                "candidate_id":
                candidate_id,
                **record,
            }

        def search(
            self,
            query_embedding,
            top_k=10,
        ):
            results = []

            for cid, data in (
                self.records.items()
            ):
                similarity = (
                    float(
                        np.dot(
                            query_embedding,
                            data[
                                "embedding"
                            ],
                        )
                    )
                    /
                    (
                        np.linalg.norm(
                            query_embedding
                        )
                        * np.linalg.norm(
                            data[
                                "embedding"
                            ]
                        )
                    )
                )

                results.append(
                    {
                        "candidate_id":
                        cid,
                        "similarity_score":
                        similarity,
                        "metadata":
                        data[
                            "metadata"
                        ],
                    }
                )

            results.sort(
                key=lambda x:
                x[
                    "similarity_score"
                ],
                reverse=True,
            )

            return results[:top_k]

        def get_statistics(
            self,
        ):
            return {
                "total_vectors":
                len(
                    self.records
                ),
                "embedding_dimension":
                3,
                "memory_usage_mb":
                0.001,
            }

    candidates = [
        {
            "candidate_id":
            "C001",
            "name":
            "Alice",
        },
        {
            "candidate_id":
            "C002",
            "name":
            "Bob",
        },
        {
            "candidate_id":
            "C003",
            "name":
            "Charlie",
        },
    ]

    service = RetrievalService(
        vector_store=
        MockVectorStore(),
        embedding_generator=
        MockEmbeddingGenerator(),
    )

    indexed = (
        service
        .index_candidates(
            candidates
        )
    )

    print(
        f"\nIndexed: "
        f"{indexed}"
    )

    print(
        "\n=== RETRIEVAL ==="
    )

    results = (
        service
        .retrieve_candidates(
            "Python Backend Engineer",
            top_k=3,
        )
    )

    for result in results:

        print(
            result
        )

    print(
        "\n=== SIMILAR ==="
    )

    similar = (
        service
        .retrieve_similar_candidates(
            "C001",
            top_k=2,
        )
    )

    for result in similar:

        print(
            result
        )

    print(
        "\n=== STATS ==="
    )

    print(
        service
        .get_retrieval_statistics()
    )

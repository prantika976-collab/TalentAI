"""
vector_store.py

Production-quality vector storage and retrieval module for the
TalentMatch AI Candidate Ranking System.

Repository Location
-------------------
app/embeddings/vector_store.py

Purpose
-------
Store, index, retrieve, and manage candidate embeddings for
semantic candidate-job matching.

This module sits between:

- embedding_generator.py
- semantic_search.py

Features
--------
- Candidate embedding storage
- Fast cosine similarity search
- Batch retrieval
- Vector validation
- Persistence
- Metadata support
- Statistics generation
- NumPy vectorized operations

"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional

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
# Dataclasses
# ---------------------------------------------------------------------


@dataclass(slots=True)
class VectorRecord:
    """
    Vector record stored in the vector store.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    embedding : np.ndarray
        Candidate embedding vector.

    metadata : Dict[str, Any]
        Optional candidate metadata.
    """

    candidate_id: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


# ---------------------------------------------------------------------
# Vector Store
# ---------------------------------------------------------------------


class VectorStore:
    """
    High-performance in-memory vector store.

    Responsibilities
    ----------------
    - Store candidate embeddings
    - Perform similarity search
    - Batch retrieval
    - Persistence
    - Statistics generation
    """

    def __init__(self) -> None:
        """
        Initialize vector store.
        """

        self._records: Dict[
            str,
            VectorRecord,
        ] = {}

        self._embedding_matrix: Optional[
            np.ndarray
        ] = None

        self._candidate_ids: List[
            str
        ] = []

        self._embedding_dimension: Optional[
            int
        ] = None

        self._index_dirty = True

    # -----------------------------------------------------------------
    # Candidate Management
    # -----------------------------------------------------------------

    def add_candidate(
        self,
        candidate_id: str,
        embedding: np.ndarray,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> None:
        """
        Add candidate embedding.

        Parameters
        ----------
        candidate_id : str

        embedding : np.ndarray

        metadata : Dict[str, Any] | None
        """

        try:
            self._validate_candidate_id(
                candidate_id
            )

            embedding = (
                self._validate_embedding(
                    embedding
                )
            )

            if (
                candidate_id
                in self._records
            ):
                raise ValueError(
                    f"Candidate "
                    f"'{candidate_id}' "
                    f"already exists."
                )

            if (
                self._embedding_dimension
                is None
            ):
                self._embedding_dimension = (
                    embedding.shape[0]
                )

            elif (
                embedding.shape[0]
                != self._embedding_dimension
            ):
                raise ValueError(
                    "Embedding dimension "
                    "mismatch."
                )

            self._records[
                candidate_id
            ] = VectorRecord(
                candidate_id=
                candidate_id,
                embedding=
                embedding,
                metadata=
                metadata or {},
            )

            self._index_dirty = True

        except Exception as exc:
            logger.exception(
                "Failed to add candidate."
            )
            raise

    def add_candidates(
        self,
        records: List[
            VectorRecord
        ],
    ) -> None:
        """
        Add multiple candidates.
        """

        for record in records:
            self.add_candidate(
                candidate_id=
                record.candidate_id,
                embedding=
                record.embedding,
                metadata=
                record.metadata,
            )

    def get_candidate(
        self,
        candidate_id: str,
    ) -> Optional[VectorRecord]:
        """
        Retrieve candidate.
        """

        return self._records.get(
            candidate_id
        )

    def remove_candidate(
        self,
        candidate_id: str,
    ) -> bool:
        """
        Remove candidate.
        """

        if (
            candidate_id
            not in self._records
        ):
            return False

        del self._records[
            candidate_id
        ]

        self._index_dirty = True

        return True

    def update_candidate(
        self,
        candidate_id: str,
        embedding: np.ndarray,
        metadata: Optional[
            Dict[str, Any]
        ] = None,
    ) -> None:
        """
        Update candidate vector.
        """

        if (
            candidate_id
            not in self._records
        ):
            raise KeyError(
                f"{candidate_id} "
                f"not found."
            )

        embedding = (
            self._validate_embedding(
                embedding
            )
        )

        if (
            embedding.shape[0]
            != self._embedding_dimension
        ):
            raise ValueError(
                "Embedding dimension "
                "mismatch."
            )

        self._records[
            candidate_id
        ] = VectorRecord(
            candidate_id=
            candidate_id,
            embedding=
            embedding,
            metadata=
            metadata or {},
        )

        self._index_dirty = True

    def candidate_exists(
        self,
        candidate_id: str,
    ) -> bool:
        """
        Check existence.
        """

        return (
            candidate_id
            in self._records
        )

    # -----------------------------------------------------------------
    # Search
    # -----------------------------------------------------------------

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> List[
        Dict[str, Any]
    ]:
        """
        Similarity search.

        Parameters
        ----------
        query_embedding : np.ndarray

        top_k : int

        Returns
        -------
        List[Dict]
        """

        try:
            if not self._records:
                return []

            query_embedding = (
                self._validate_embedding(
                    query_embedding
                )
            )

            self._build_index()

            similarities = (
                self._cosine_similarity(
                    query_embedding
                )
            )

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

            for idx in indices:

                candidate_id = (
                    self._candidate_ids[
                        idx
                    ]
                )

                record = (
                    self._records[
                        candidate_id
                    ]
                )

                results.append(
                    {
                        "candidate_id":
                        candidate_id,
                        "similarity_score":
                        float(
                            similarities[
                                idx
                            ]
                        ),
                        "metadata":
                        record.metadata,
                    }
                )

            return results

        except Exception as exc:
            logger.exception(
                "Search failed."
            )
            raise

    def batch_search(
        self,
        query_embeddings:
        np.ndarray,
        top_k: int = 10,
    ) -> List[
        List[
            Dict[str, Any]
        ]
    ]:
        """
        Batch similarity search.
        """

        try:
            if (
                len(self._records)
                == 0
            ):
                return []

            self._build_index()

            query_embeddings = (
                np.asarray(
                    query_embeddings,
                    dtype=np.float32,
                )
            )

            query_norms = (
                np.linalg.norm(
                    query_embeddings,
                    axis=1,
                    keepdims=True,
                )
            )

            matrix_norms = (
                np.linalg.norm(
                    self._embedding_matrix,
                    axis=1,
                )
            )

            similarity_matrix = (
                query_embeddings
                @ self._embedding_matrix.T
            )

            similarity_matrix /= (
                query_norms
                * matrix_norms
                + 1e-10
            )

            all_results = []

            for row in (
                similarity_matrix
            ):

                indices = (
                    np.argpartition(
                        row,
                        -top_k,
                    )[-top_k:]
                )

                indices = indices[
                    np.argsort(
                        row[
                            indices
                        ]
                    )[::-1]
                ]

                query_results = []

                for idx in indices:

                    candidate_id = (
                        self._candidate_ids[
                            idx
                        ]
                    )

                    query_results.append(
                        {
                            "candidate_id":
                            candidate_id,
                            "similarity_score":
                            float(
                                row[idx]
                            ),
                            "metadata":
                            self._records[
                                candidate_id
                            ].metadata,
                        }
                    )

                all_results.append(
                    query_results
                )

            return all_results

        except Exception:
            logger.exception(
                "Batch search failed."
            )
            raise

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    def save(
        self,
        path: str,
    ) -> None:
        """
        Save vector store.
        """

        try:
            payload = {
                "records":
                self._records,
                "dimension":
                self._embedding_dimension,
            }

            with open(
                path,
                "wb",
            ) as file:
                pickle.dump(
                    payload,
                    file,
                )

            logger.info(
                "Vector store saved: %s",
                path,
            )

        except Exception:
            logger.exception(
                "Failed to save store."
            )
            raise

    @classmethod
    def load(
        cls,
        path: str,
    ) -> "VectorStore":
        """
        Load vector store.
        """

        try:
            with open(
                path,
                "rb",
            ) as file:
                payload = (
                    pickle.load(
                        file
                    )
                )

            store = cls()

            store._records = (
                payload[
                    "records"
                ]
            )

            store._embedding_dimension = (
                payload[
                    "dimension"
                ]
            )

            store._index_dirty = True

            logger.info(
                "Vector store loaded."
            )

            return store

        except Exception:
            logger.exception(
                "Failed to load store."
            )
            raise

    # -----------------------------------------------------------------
    # Statistics
    # -----------------------------------------------------------------

    def get_statistics(
        self,
    ) -> Dict[str, Any]:
        """
        Return vector store statistics.
        """

        self._build_index()

        memory_usage_mb = 0.0

        if (
            self._embedding_matrix
            is not None
        ):
            memory_usage_mb = (
                self._embedding_matrix
                .nbytes
                / 1024
                / 1024
            )

        return {
            "total_vectors":
            len(self._records),
            "embedding_dimension":
            self._embedding_dimension
            or 0,
            "memory_usage_mb":
            round(
                memory_usage_mb,
                4,
            ),
        }

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    def _build_index(
        self,
    ) -> None:
        """
        Build matrix index.
        """

        if (
            not self._index_dirty
        ):
            return

        self._candidate_ids = list(
            self._records.keys()
        )

        if not self._candidate_ids:

            self._embedding_matrix = (
                None
            )

            return

        self._embedding_matrix = (
            np.vstack(
                [
                    self._records[
                        cid
                    ].embedding
                    for cid in
                    self._candidate_ids
                ]
            )
        )

        self._index_dirty = False

    def _cosine_similarity(
        self,
        query_embedding:
        np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity.
        """

        matrix = (
            self._embedding_matrix
        )

        query_norm = (
            np.linalg.norm(
                query_embedding
            )
        )

        matrix_norm = (
            np.linalg.norm(
                matrix,
                axis=1,
            )
        )

        similarities = (
            matrix
            @ query_embedding
        )

        similarities /= (
            matrix_norm
            * query_norm
            + 1e-10
        )

        return similarities

    @staticmethod
    def _validate_embedding(
        embedding: np.ndarray,
    ) -> np.ndarray:
        """
        Validate embedding.
        """

        if embedding is None:
            raise ValueError(
                "Embedding cannot "
                "be None."
            )

        embedding = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if embedding.ndim != 1:
            raise ValueError(
                "Embedding must be "
                "1-dimensional."
            )

        if embedding.size == 0:
            raise ValueError(
                "Embedding is empty."
            )

        return embedding

    @staticmethod
    def _validate_candidate_id(
        candidate_id: str,
    ) -> None:
        """
        Validate candidate ID.
        """

        if (
            not isinstance(
                candidate_id,
                str,
            )
            or not candidate_id
        ):
            raise ValueError(
                "Invalid candidate ID."
            )


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    store = VectorStore()

    emb1 = np.random.rand(
        384
    ).astype(np.float32)

    emb2 = np.random.rand(
        384
    ).astype(np.float32)

    emb3 = np.random.rand(
        384
    ).astype(np.float32)

    store.add_candidate(
        candidate_id="C001",
        embedding=emb1,
        metadata={
            "name":
            "Alice"
        },
    )

    store.add_candidate(
        candidate_id="C002",
        embedding=emb2,
        metadata={
            "name":
            "Bob"
        },
    )

    store.add_candidate(
        candidate_id="C003",
        embedding=emb3,
        metadata={
            "name":
            "Charlie"
        },
    )

    print(
        "\n=== STORE STATISTICS ==="
    )

    print(
        store.get_statistics()
    )

    query = np.random.rand(
        384
    ).astype(np.float32)

    print(
        "\n=== SEARCH RESULTS ==="
    )

    results = store.search(
        query_embedding=query,
        top_k=2,
    )

    for result in results:
        print(result)

    save_path = (
        "candidate_vectors.pkl"
    )

    store.save(save_path)

    loaded_store = (
        VectorStore.load(
            save_path
        )
    )

    print(
        "\n=== LOADED STORE ==="
    )

    print(
        loaded_store
        .get_statistics()
    )

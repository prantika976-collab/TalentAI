"""
embedding_generator.py

Production-quality embedding generation module for the
Redrob AI Candidate Ranking System.

This module generates semantic embeddings for:

- Candidate Profiles
- Job Descriptions

using Sentence Transformers.

Features
--------
- Configurable embedding models
- Batch embedding generation
- Cosine similarity computation
- Embedding persistence
- Dimension detection
- Logging
- Type hints
- Exception handling
- PEP8 compliant

Default Model
-------------
sentence-transformers/all-MiniLM-L6-v2

Recommended for:
- Semantic Search
- Candidate Retrieval
- Job Matching
- Large-scale ranking pipelines

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------
# Project Imports
# ---------------------------------------------------------------------

try:
    from candidate_parser import (
        CandidateParser,
        CandidateProfile,
    )
except ImportError as e:
    print(
        "\nIMPORT ERROR IN EMBEDDING_GENERATOR:\n",
        e,
    )

    CandidateProfile = dict
    CandidateParser = None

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
# Embedding Generator
# ---------------------------------------------------------------------


class EmbeddingGenerator:
    """
    Generates semantic embeddings for candidates
    and job descriptions.

    Parameters
    ----------
    model_name : str, optional

    Default:
        sentence-transformers/all-MiniLM-L6-v2
    """

    DEFAULT_MODEL = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        """
        Initialize embedding model.

        Parameters
        ----------
        model_name : str
            SentenceTransformer model name.
        """
        self.model_name = model_name

        try:
            logger.info(
                "Loading embedding model: %s",
                model_name,
            )

            self.model = SentenceTransformer(
                model_name,
                device="cpu",
            )

            logger.info(
                "Embedding model loaded successfully."
            )

        except Exception as exc:
            logger.exception(
                "Failed to load embedding model."
            )
            raise RuntimeError(
                f"Unable to load model: {model_name}"
            ) from exc

    # -----------------------------------------------------------------
    # Public Methods
    # -----------------------------------------------------------------

    def generate_candidate_embedding(
        self,
        candidate: CandidateProfile,
    ) -> np.ndarray:
        """
        Generate embedding for a single candidate.

        Uses CandidateParser.build_candidate_document()
        to create semantic text.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        np.ndarray
        """
        try:
            text = self._candidate_to_text(
                candidate
            )

            embedding = self.model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            return embedding

        except Exception as exc:
            logger.exception(
                "Failed generating candidate embedding."
            )
            raise RuntimeError(
                "Candidate embedding generation failed."
            ) from exc

    def generate_candidate_embeddings(
        self,
        candidates: List[CandidateProfile],
        batch_size: int = 128,
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """
        Generate embeddings for multiple candidates.

        Optimized for large-scale datasets
        (100k+ candidates).

        Parameters
        ----------
        candidates : List[CandidateProfile]

        batch_size : int
            Encoding batch size.

        show_progress_bar : bool

        Returns
        -------
        np.ndarray

        Shape:
            (num_candidates, embedding_dim)
        """
        try:
            logger.info(
                "Generating embeddings for %s candidates.",
                len(candidates),
            )

            texts = [
                self._candidate_to_text(candidate)
                for candidate in candidates
            ]

            print("\n=== TEXTS INSIDE GENERATE_CANDIDATE_EMBEDDINGS ===")

            for i, text in enumerate(texts):
                print(
                    f"Candidate {i}:",
                    repr(text[:300])
                )

            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            logger.info(
                "Generated embeddings with shape %s",
                embeddings.shape,
            )

            return embeddings

        except Exception as exc:
            logger.exception(
                "Batch embedding generation failed."
            )
            raise RuntimeError(
                "Unable to generate candidate embeddings."
            ) from exc
            
    def generate_text_embeddings(
    self,
    texts: list[str],
    batch_size: int = 128,
    ) -> np.ndarray:
    
        try:
            embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
         )

            return embeddings

        except Exception as exc:
            logger.exception(
            "Batch text embedding generation failed."
        )

            raise RuntimeError(
            "Unable to generate text embeddings."
            ) from exc
    
    def generate_job_embedding(
        self,
        job_description: str,
    ) -> np.ndarray:
        """
        Generate embedding for a job description.

        Parameters
        ----------
        job_description : str

        Returns
        -------
        np.ndarray
        """
        try:
            embedding = self.model.encode(
                job_description,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )

            return embedding

        except Exception as exc:
            logger.exception(
                "Job embedding generation failed."
            )
            raise RuntimeError(
                "Unable to generate job embedding."
            ) from exc

    def save_embeddings(
        self,
        embeddings: np.ndarray,
        filepath: str,
    ) -> None:
        """
        Save embeddings to disk.

        Parameters
        ----------
        embeddings : np.ndarray

        filepath : str
        """
        try:
            path = Path(filepath)

            path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.save(path, embeddings)

            logger.info(
                "Embeddings saved to %s",
                filepath,
            )

        except Exception as exc:
            logger.exception(
                "Failed saving embeddings."
            )
            raise RuntimeError(
                "Embedding save failed."
            ) from exc

    def load_embeddings(
        self,
        filepath: str,
    ) -> np.ndarray:
        """
        Load embeddings from disk.

        Parameters
        ----------
        filepath : str

        Returns
        -------
        np.ndarray
        """
        try:
            embeddings = np.load(filepath)

            logger.info(
                "Loaded embeddings from %s",
                filepath,
            )

            return embeddings

        except Exception as exc:
            logger.exception(
                "Failed loading embeddings."
            )
            raise RuntimeError(
                "Embedding load failed."
            ) from exc

    def compute_similarity(
        self,
        candidate_embedding: np.ndarray,
        job_embedding: np.ndarray,
    ) -> float:
        """
        Compute cosine similarity.

        Returns score between:

        0.0 -> no similarity
        1.0 -> identical

        Parameters
        ----------
        candidate_embedding : np.ndarray

        job_embedding : np.ndarray

        Returns
        -------
        float
        """
        try:
            similarity = cosine_similarity(
                candidate_embedding.reshape(
                    1,
                    -1,
                ),
                job_embedding.reshape(
                    1,
                    -1,
                ),
            )[0][0]

            similarity = (
                similarity + 1.0
            ) / 2.0

            similarity = max(
                0.0,
                min(
                    1.0,
                    float(similarity),
                ),
            )

            return similarity

        except Exception as exc:
            logger.exception(
                "Similarity computation failed."
            )
            raise RuntimeError(
                "Unable to compute similarity."
            ) from exc

    def get_embedding_dimension(
        self,
    ) -> int:
        """
        Detect embedding dimension.

        Returns
        -------
        int
        """
        try:
            sample = self.model.encode(
                "sample",
                convert_to_numpy=True,
            )

            return int(sample.shape[0])

        except Exception as exc:
            logger.exception(
                "Failed retrieving embedding dimension."
            )
            raise RuntimeError(
                "Dimension detection failed."
            ) from exc

    # -----------------------------------------------------------------
    # Internal Helpers
    # -----------------------------------------------------------------

    def _candidate_to_text(
        self,
        candidate: CandidateProfile,
    ) -> str:
        """
        Convert candidate profile into
        semantic-search text.

        Uses:

        CandidateParser.build_candidate_document()

        whenever available.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        str
        """
        try:
            if (
                CandidateParser is not None
                and hasattr(
                    CandidateParser,
                    "build_candidate_document",
                )
            ):
                parser = CandidateParser()

                return (
                    parser.build_candidate_document(
                        candidate
                    )
                )

            if isinstance(candidate, dict):
                return candidate.get(
                    "candidate_document",
                    "",
                )

            return str(candidate)

        except Exception as exc:
            logger.warning(
                "Fallback candidate text generation used."
            )

            if isinstance(candidate, dict):
                return candidate.get(
                    "candidate_document",
                    "",
                )

            return str(candidate)

    # -----------------------------------------------------------------
    # Convenience Utility
    # -----------------------------------------------------------------

    def rank_candidates(
        self,
        candidate_embeddings: np.ndarray,
        job_embedding: np.ndarray,
    ) -> np.ndarray:
        """
        Compute similarity scores for an entire
        candidate matrix.

        Useful for retrieval pipelines.

        Parameters
        ----------
        candidate_embeddings : np.ndarray
            Shape:
            (N, embedding_dim)

        job_embedding : np.ndarray
            Shape:
            (embedding_dim,)

        Returns
        -------
        np.ndarray
            Similarity scores.
        """
        similarities = cosine_similarity(
            candidate_embeddings,
            job_embedding.reshape(
                1,
                -1,
            ),
        )

        similarities = (
            similarities.flatten() + 1.0
        ) / 2.0

        return similarities


# ---------------------------------------------------------------------
# Example Usage
# ---------------------------------------------------------------------


def main() -> None:
    """
    Example usage.
    """

    generator = EmbeddingGenerator()

    sample_candidate = {
        "candidate_id": "CAND_001",
        "profile": {
            "headline": (
                "Senior Python Backend Engineer"
            ),
            "summary": (
                "Experienced engineer in "
                "distributed systems, APIs, "
                "cloud platforms and ML."
            ),
            "current_title":
                "Senior Backend Engineer",
            "current_industry":
                "Software",
        },
        "skills": [
            {"name": "Python"},
            {"name": "FastAPI"},
            {"name": "AWS"},
            {"name": "Docker"},
        ],
        "candidate_document": """
        Senior Python Backend Engineer

        Skills:
        Python, FastAPI, AWS, Docker

        Experience:
        Distributed systems,
        machine learning,
        cloud engineering.
        """,
    }

    job_description = """
    Looking for a Senior Backend Engineer
    with experience in Python, FastAPI,
    AWS, Docker and scalable APIs.
    """

    candidate_embedding = (
        generator.generate_candidate_embedding(
            sample_candidate
        )
    )

    job_embedding = (
        generator.generate_job_embedding(
            job_description
        )
    )

    similarity = (
        generator.compute_similarity(
            candidate_embedding,
            job_embedding,
        )
    )

    print(
        f"Embedding Dimension: "
        f"{generator.get_embedding_dimension()}"
    )

    print(
        f"Similarity Score: "
        f"{similarity:.4f}"
    )

    generator.save_embeddings(
        np.array([candidate_embedding]),
        "embeddings.npy",
    )

    loaded = generator.load_embeddings(
        "embeddings.npy"
    )

    print(
        f"Loaded Shape: {loaded.shape}"
    )

if __name__ == "__main__":
    main()
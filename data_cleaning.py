"""
data_cleaning.py

Production-quality data cleaning and validation module for the
TalentMatch AI Candidate Ranking System.

Repository Location
-------------------
app/preprocessing/data_cleaning.py

Purpose
-------
Normalize and validate candidate records before feature
engineering, embedding generation, semantic search,
and candidate scoring.

Features
--------
- Whitespace normalization
- Lowercasing selected text fields
- Null replacement
- Empty collection handling
- Duplicate skill removal
- Duplicate work history removal
- Candidate validation
- Batch processing
- Statistics generation
- Defensive programming

"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List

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
# Configuration
# ---------------------------------------------------------------------

LOWERCASE_FIELDS = {
    "headline",
    "summary",
    "current_title",
    "current_company",
    "current_industry",
    "title",
    "company",
    "industry",
    "description",
    "name",
}

# ---------------------------------------------------------------------
# Result Model
# ---------------------------------------------------------------------


@dataclass(slots=True)
class CleaningResult:
    """
    Result of candidate cleaning.

    Attributes
    ----------
    candidate_id : str
        Candidate identifier.

    cleaned_candidate : Dict[str, Any]
        Cleaned candidate record.

    fields_cleaned : List[str]
        Names of cleaning operations applied.

    validation_errors : List[str]
        Validation issues found.
    """

    candidate_id: str
    cleaned_candidate: Dict[str, Any]
    fields_cleaned: List[str]
    validation_errors: List[str]


# ---------------------------------------------------------------------
# Data Cleaner
# ---------------------------------------------------------------------


class DataCleaner:
    """
    Candidate data cleaning and validation engine.
    """

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def clean_candidate(
        self,
        candidate: CandidateProfile,
    ) -> CleaningResult:
        """
        Clean and validate a candidate record.

        Parameters
        ----------
        candidate : CandidateProfile

        Returns
        -------
        CleaningResult
        """

        try:
            cleaned = copy.deepcopy(candidate)

            candidate_id = (
                self._get_candidate_id(
                    cleaned
                )
            )

            operations: List[str] = []

            self._normalize_strings(
                cleaned,
                operations,
            )

            self._replace_nulls(
                cleaned,
                operations,
            )

            self._handle_empty_collections(
                cleaned,
                operations,
            )

            self._remove_duplicate_skills(
                cleaned,
                operations,
            )

            self._remove_duplicate_work_history(
                cleaned,
                operations,
            )

            validation_errors = (
                self.validate_candidate(
                    cleaned
                )
            )

            return CleaningResult(
                candidate_id=
                candidate_id,
                cleaned_candidate=
                cleaned,
                fields_cleaned=
                operations,
                validation_errors=
                validation_errors,
            )

        except Exception as exc:
            logger.exception(
                "Candidate cleaning failed."
            )

            raise RuntimeError(
                "Failed to clean candidate."
            ) from exc

    def clean_candidates(
        self,
        candidates: List[
            CandidateProfile
        ],
    ) -> List[CleaningResult]:
        """
        Clean multiple candidates.
        """

        logger.info(
            "Cleaning %s candidate records.",
            len(candidates),
        )

        return [
            self.clean_candidate(
                candidate
            )
            for candidate in candidates
        ]

    def validate_candidate(
        self,
        candidate: Dict[str, Any],
    ) -> List[str]:
        """
        Validate candidate structure.

        Parameters
        ----------
        candidate : Dict[str, Any]

        Returns
        -------
        List[str]
            Validation errors.
        """

        errors: List[str] = []

        if not candidate.get(
            "candidate_id"
        ):
            errors.append(
                "candidate_id_missing"
            )

        profile = candidate.get(
            "profile"
        )

        if not isinstance(
            profile,
            dict,
        ):
            errors.append(
                "profile_missing"
            )

        skills = candidate.get(
            "skills",
            [],
        )

        if not isinstance(
            skills,
            list,
        ):
            errors.append(
                "invalid_skills_format"
            )

        history = candidate.get(
            "career_history",
            [],
        )

        if not isinstance(
            history,
            list,
        ):
            errors.append(
                "invalid_career_history_format"
            )

        return errors

    def get_statistics(
        self,
        results: List[
            CleaningResult
        ],
    ) -> Dict[str, float]:
        """
        Generate cleaning statistics.
        """

        if not results:
            return {
                "total_candidates": 0,
                "mean_cleaned_fields": 0.0,
                "median_cleaned_fields": 0.0,
                "max_cleaned_fields": 0.0,
                "min_cleaned_fields": 0.0,
                "std_cleaned_fields": 0.0,
                "total_validation_errors": 0,
            }

        cleaned_counts = [
            len(
                result.fields_cleaned
            )
            for result in results
        ]

        validation_count = sum(
            len(
                result.validation_errors
            )
            for result in results
        )

        return {
            "total_candidates":
                len(results),
            "mean_cleaned_fields":
                round(
                    mean(
                        cleaned_counts
                    ),
                    2,
                ),
            "median_cleaned_fields":
                round(
                    median(
                        cleaned_counts
                    ),
                    2,
                ),
            "max_cleaned_fields":
                max(cleaned_counts),
            "min_cleaned_fields":
                min(cleaned_counts),
            "std_cleaned_fields":
                round(
                    float(
                        np.std(
                            cleaned_counts
                        )
                    ),
                    2,
                ),
            "total_validation_errors":
                validation_count,
        }

    # -----------------------------------------------------------------
    # Cleaning Methods
    # -----------------------------------------------------------------

    def _normalize_strings(
        self,
        obj: Any,
        operations: List[str],
    ) -> None:
        """
        Normalize whitespace and lowercase
        selected text fields recursively.
        """

        if isinstance(obj, dict):

            for key, value in obj.items():

                if isinstance(
                    value,
                    str,
                ):

                    cleaned = (
                        self._normalize_text(
                            value
                        )
                    )

                    if (
                        key
                        in LOWERCASE_FIELDS
                    ):
                        cleaned = (
                            cleaned.lower()
                        )

                    if cleaned != value:
                        operations.append(
                            f"normalized_{key}"
                        )

                    obj[key] = cleaned

                else:
                    self._normalize_strings(
                        value,
                        operations,
                    )

        elif isinstance(obj, list):

            for item in obj:
                self._normalize_strings(
                    item,
                    operations,
                )

    def _replace_nulls(
        self,
        obj: Any,
        operations: List[str],
    ) -> None:
        """
        Replace null values recursively.
        """

        if isinstance(obj, dict):

            for key, value in list(
                obj.items()
            ):

                if value is None:

                    obj[key] = ""

                    operations.append(
                        f"null_replaced_{key}"
                    )

                else:
                    self._replace_nulls(
                        value,
                        operations,
                    )

        elif isinstance(obj, list):

            for item in obj:
                self._replace_nulls(
                    item,
                    operations,
                )

    def _handle_empty_collections(
        self,
        candidate: Dict[str, Any],
        operations: List[str],
    ) -> None:
        """
        Ensure common collections exist.
        """

        defaults = {
            "skills": [],
            "career_history": [],
            "education": [],
            "certifications": [],
            "languages": [],
        }

        for key, default in (
            defaults.items()
        ):

            value = candidate.get(
                key
            )

            if value is None:

                candidate[key] = (
                    default
                )

                operations.append(
                    f"default_{key}"
                )

    def _remove_duplicate_skills(
        self,
        candidate: Dict[str, Any],
        operations: List[str],
    ) -> None:
        """
        Remove duplicate skills.
        """

        skills = candidate.get(
            "skills",
            [],
        )

        if not isinstance(
            skills,
            list,
        ):
            return

        seen = set()
        unique = []

        for skill in skills:

            if isinstance(
                skill,
                dict,
            ):
                name = str(
                    skill.get(
                        "name",
                        "",
                    )
                ).lower()

            else:
                name = str(
                    skill
                ).lower()

            if name not in seen:
                seen.add(name)
                unique.append(
                    skill
                )

        if len(unique) != len(
            skills
        ):
            operations.append(
                "duplicate_skills_removed"
            )

        candidate["skills"] = (
            unique
        )

    def _remove_duplicate_work_history(
        self,
        candidate: Dict[str, Any],
        operations: List[str],
    ) -> None:
        """
        Remove duplicate work history entries.
        """

        history = candidate.get(
            "career_history",
            [],
        )

        if not isinstance(
            history,
            list,
        ):
            return

        seen = set()
        unique = []

        for item in history:

            if not isinstance(
                item,
                dict,
            ):
                continue

            signature = (
                str(
                    item.get(
                        "company",
                        "",
                    )
                ).lower(),
                str(
                    item.get(
                        "title",
                        "",
                    )
                ).lower(),
                str(
                    item.get(
                        "duration_months",
                        "",
                    )
                ),
            )

            if signature not in seen:

                seen.add(
                    signature
                )

                unique.append(
                    item
                )

        if len(unique) != len(
            history
        ):
            operations.append(
                (
                    "duplicate_work_history_removed"
                )
            )

        candidate[
            "career_history"
        ] = unique

    # -----------------------------------------------------------------
    # Utility Methods
    # -----------------------------------------------------------------

    @staticmethod
    def _normalize_text(
        text: str,
    ) -> str:
        """
        Normalize whitespace.
        """

        return re.sub(
            r"\s+",
            " ",
            str(text).strip(),
        )

    @staticmethod
    def _get_candidate_id(
        candidate: Any,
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

    sample_candidates = [
        {
            "candidate_id":
                "C001",
            "profile": {
                "headline":
                    "  Senior Python Engineer  ",
                "summary":
                    " Experienced   Backend Developer ",
            },
            "skills": [
                {
                    "name":
                        "Python"
                },
                {
                    "name":
                        "python"
                },
                {
                    "name":
                        "AWS"
                },
            ],
            "career_history": [
                {
                    "company":
                        "ABC",
                    "title":
                        "Engineer",
                    "duration_months":
                        24,
                },
                {
                    "company":
                        "ABC",
                    "title":
                        "Engineer",
                    "duration_months":
                        24,
                },
            ],
        },
        {
            "candidate_id":
                "C002",
            "profile": {},
            "skills": None,
            "career_history": None,
        },
        {
            "profile": {
                "headline":
                    "Missing Candidate ID"
            }
        },
    ]

    cleaner = DataCleaner()

    results = (
        cleaner.clean_candidates(
            sample_candidates
        )
    )

    print(
        "\n=== CLEANING RESULTS ===\n"
    )

    for result in results:

        print(
            f"Candidate: "
            f"{result.candidate_id}"
        )

        print(
            "Fields Cleaned:",
            result.fields_cleaned,
        )

        print(
            "Validation Errors:",
            result.validation_errors,
        )

        print(
            "Cleaned Candidate:",
            result.cleaned_candidate,
        )

        print(
            "-" * 60
        )

    print(
        "\n=== STATISTICS ===\n"
    )

    print(
        cleaner.get_statistics(
            results
        )
    )

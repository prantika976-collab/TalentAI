"""
candidate_parser.py

Production-quality candidate parser for the Redrob Candidate Profile Schema.

Features:
- JSONL loading
- Candidate normalization
- Semantic document generation
- Batch processing
- Type hints
- Logging
- Safe handling of missing fields
- PEP8 compliant
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

CandidateProfile = Dict[str, Any]

# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------

logger = logging.getLogger(__name__)

if not logger.handlers:
    logging.basicConfig( 
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


class CandidateParser:
    """
    Parser for Redrob candidate profiles.

    This class standardizes candidate records and generates
    semantic-search-ready candidate documents.
    """

    def load_jsonl(self, filepath: str) -> List[Dict[str, Any]]:
        """
        Load candidate records from a JSONL file.

        Parameters
        ----------
        filepath : str
            Path to JSONL file.

        Returns
        -------
        List[Dict[str, Any]]
            List of candidate records.
        """
        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        records: List[Dict[str, Any]] = []

        logger.info("Loading JSONL file: %s", filepath)

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                line = line.strip()

                if not line:
                    continue

                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping invalid JSON on line %s: %s",
                        line_number,
                        exc,
                    )

        logger.info("Loaded %s candidate records", len(records))
        return records

    def parse_candidate(
        self,
        candidate_record: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Parse and standardize a single candidate record.

        Parameters
        ----------
        candidate_record : Dict[str, Any]
            Raw candidate data.

        Returns
        -------
        Dict[str, Any]
            Standardized candidate dictionary.
        """
        profile = candidate_record.get("profile", {})
        signals = candidate_record.get("redrob_signals", {})

        standardized_candidate = {
            "candidate_id": candidate_record.get("candidate_id", ""),
            "profile": {
                "headline": profile.get("headline", ""),
                "summary": profile.get("summary", ""),
                "years_of_experience": profile.get(
                    "years_of_experience",
                    0,
                ),
                "current_title": profile.get("current_title", ""),
                "current_company": profile.get("current_company", ""),
                "current_industry": profile.get(
                    "current_industry",
                    "",
                ),
            },
            "career_history": candidate_record.get(
                "career_history",
                [],
            ),
            "education": candidate_record.get(
                "education",
                [],
            ),
            "skills": candidate_record.get(
                "skills",
                [],
            ),
            "certifications": candidate_record.get(
                "certifications",
                [],
            ),
            "languages": candidate_record.get(
                "languages",
                [],
            ),
            "redrob_signals": {
                "profile_completeness_score": signals.get(
                    "profile_completeness_score",
                    0,
                ),
                "recruiter_response_rate": signals.get(
                    "recruiter_response_rate",
                    0,
                ),
                "github_activity_score": signals.get(
                    "github_activity_score",
                    -1,
                ),
                "interview_completion_rate": signals.get(
                    "interview_completion_rate",
                    0,
                ),
                "offer_acceptance_rate": signals.get(
                    "offer_acceptance_rate",
                    -1,
                ),
                "search_appearance_30d": signals.get(
                    "search_appearance_30d",
                    0,
                ),
                "saved_by_recruiters_30d": signals.get(
                    "saved_by_recruiters_30d",
                    0,
                ),
                "open_to_work_flag": signals.get(
                    "open_to_work_flag",
                    False,
                ),
            },
        }

        standardized_candidate[
            "candidate_document"
        ] = self.build_candidate_document(
            standardized_candidate
        )

        return standardized_candidate

    def parse_batch(
        self,
        records: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Parse multiple candidate records.

        Parameters
        ----------
        records : List[Dict[str, Any]]
            Raw candidate records.

        Returns
        -------
        List[Dict[str, Any]]
            Standardized candidate records.
        """
        logger.info("Parsing %s candidates", len(records))

        parsed_records = [
            self.parse_candidate(record)
            for record in records
        ]

        logger.info(
            "Successfully parsed %s candidates",
            len(parsed_records),
        )

        return parsed_records

    def build_candidate_document(
        self,
        candidate: Dict[str, Any],
    ) -> str:
        """
        Build a semantic-search-ready candidate document.

        Parameters
        ----------
        candidate : Dict[str, Any]
            Standardized candidate dictionary.

        Returns
        -------
        str
            Candidate document text.
        """
        profile = candidate.get("profile", {})
        skills = candidate.get("skills", [])
        career_history = candidate.get(
            "career_history",
            [],
        )
        education = candidate.get("education", [])
        certifications = candidate.get(
            "certifications",
            [],
        )

        headline = profile.get("headline", "")
        summary = profile.get("summary", "")
        current_title = profile.get(
            "current_title",
            "",
        )
        current_industry = profile.get(
            "current_industry",
            "",
        )

        skill_names = [
            skill.get("name", "")
            for skill in skills
            if skill.get("name")
        ]

        career_blocks: List[str] = []

        for role in career_history:
            title = role.get("title", "Unknown Role")
            company = role.get("company", "Unknown Company")
            description = role.get("description", "")

            career_blocks.append(
                f"{title} at {company}:\n{description}"
            )

        education_blocks: List[str] = []

        for edu in education:
            degree = edu.get("degree", "")
            field = edu.get(
                "field_of_study",
                "",
            )

            if degree or field:
                education_blocks.append(
                    f"{degree} in {field}".strip()
                )

        certification_blocks: List[str] = []

        for cert in certifications:
            cert_name = cert.get("name", "")
            issuer = cert.get("issuer", "")

            if cert_name:
                certification_blocks.append(
                    f"{cert_name} ({issuer})"
                    if issuer
                    else cert_name
                )

        document = (
            f"Headline:\n"
            f"{headline}\n\n"
            f"Summary:\n"
            f"{summary}\n\n"
            f"Current Role:\n"
            f"{current_title}\n\n"
            f"Industry:\n"
            f"{current_industry}\n\n"
            f"Skills:\n"
            f"{', '.join(skill_names)}\n\n"
            f"Career History:\n"
            f"{chr(10).join(career_blocks)}\n\n"
            f"Education:\n"
            f"{chr(10).join(education_blocks)}\n\n"
            f"Certifications:\n"
            f"{chr(10).join(certification_blocks)}"
        )

        return document.strip()


# -----------------------------------------------------------------------------
# Example Usage
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Example usage of CandidateParser.
    """
    parser = CandidateParser()

    sample_candidate = {
        "candidate_id": "CAND_0000001",
        "profile": {
            "headline": "Backend Engineer | SQL, Spark, Cloud",
            "summary": (
                "Software/data professional with experience "
                "building pipelines and backend systems."
            ),
            "years_of_experience": 6.9,
            "current_title": "Backend Engineer",
            "current_company": "Mindtree",
            "current_industry": "IT Services",
        },
        "career_history": [
            {
                "company": "Mindtree",
                "title": "Backend Engineer",
                "duration_months": 27,
                "description": (
                    "Built Kafka and Spark-based "
                    "streaming pipelines."
                ),
            }
        ],
        "education": [
            {
                "degree": "B.E.",
                "field_of_study": "Computer Science",
            }
        ],
        "skills": [
            {
                "name": "Python",
                "proficiency": "advanced",
                "endorsements": 15,
                "duration_months": 48,
            },
            {
                "name": "Spark",
                "proficiency": "advanced",
                "endorsements": 12,
                "duration_months": 36,
            },
        ],
        "certifications": [
            {
                "name": "AWS Certified Cloud Practitioner",
                "issuer": "AWS",
                "year": 2025,
            }
        ],
        "languages": [
            {
                "language": "English",
                "proficiency": "professional",
            }
        ],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "recruiter_response_rate": 0.75,
            "github_activity_score": 82,
            "interview_completion_rate": 0.95,
            "offer_acceptance_rate": 0.80,
            "search_appearance_30d": 150,
            "saved_by_recruiters_30d": 12,
            "open_to_work_flag": True,
        },
    }

    candidate = parser.parse_candidate(
        sample_candidate
    )

    print(
        f"Candidate ID: "
        f"{candidate['candidate_id']}\n"
    )

    print(
        candidate["candidate_document"]
    )


if __name__ == "__main__":
    main()
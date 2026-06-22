"""
schemas.py

Centralized Pydantic schemas for the TalentMatch AI API.

Repository Location
-------------------
app/api/schemas.py

Purpose
-------
Defines request and response models used by:

- routes.py
- ranking_service.py
- retrieval_service.py
- explanation_service.py

Built for:
- FastAPI
- Pydantic v2
- OpenAPI documentation
- Request validation
- Response serialization
"""

from __future__ import annotations

from typing import List

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


# ---------------------------------------------------------------------
# Base Schema
# ---------------------------------------------------------------------


class TalentMatchBaseModel(BaseModel):
    """
    Base model for all API schemas.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        validate_assignment=True,
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {}
        },
    )


# ---------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------


class JobRankingRequest(
    TalentMatchBaseModel
):
    """
    Request schema for candidate ranking.
    """

    job_description: str = Field(
        ...,
        min_length=1,
        description=(
            "Full job description used "
            "for candidate ranking."
        ),
        examples=[
            (
                "Looking for a Senior "
                "Backend Engineer with "
                "Python, FastAPI, "
                "PostgreSQL, Docker "
                "and AWS experience."
            )
        ],
    )

    top_k: int = Field(
        default=20,
        gt=0,
        le=1000,
        description=(
            "Maximum number of ranked "
            "candidates to return."
        ),
        examples=[20],
    )

    include_explanations: bool = Field(
        default=True,
        description=(
            "Include AI-generated "
            "candidate explanations."
        ),
    )

    include_validation: bool = Field(
        default=True,
        description=(
            "Include validation and "
            "integrity-related scores."
        ),
    )

    @field_validator(
        "job_description"
    )
    @classmethod
    def validate_job_description(
        cls,
        value: str,
    ) -> str:
        """
        Validate non-empty job description.
        """

        if not value.strip():
            raise ValueError(
                "job_description "
                "cannot be empty."
            )

        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "job_description": (
                    "Looking for a Senior "
                    "Backend Engineer with "
                    "Python, FastAPI, "
                    "PostgreSQL and AWS."
                ),
                "top_k": 20,
                "include_explanations": True,
                "include_validation": True,
            }
        }
    )


class CandidateSearchRequest(
    TalentMatchBaseModel
):
    """
    Semantic candidate search request.
    """

    query: str = Field(
        ...,
        min_length=1,
        description=(
            "Natural language search query."
        ),
        examples=[
            (
                "Python developer with "
                "machine learning "
                "experience"
            )
        ],
    )

    top_k: int = Field(
        default=20,
        gt=0,
        le=1000,
        description=(
            "Maximum search results."
        ),
        examples=[20],
    )

    @field_validator("query")
    @classmethod
    def validate_query(
        cls,
        value: str,
    ) -> str:
        if not value.strip():
            raise ValueError(
                "query cannot be empty."
            )

        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": (
                    "Senior Data Scientist "
                    "with NLP experience"
                ),
                "top_k": 20,
            }
        }
    )


class CandidateExplanationRequest(
    TalentMatchBaseModel
):
    """
    Candidate explanation request.
    """

    candidate_id: str = Field(
        ...,
        min_length=1,
        description=(
            "Unique candidate identifier."
        ),
        examples=["C001"],
    )

    job_description: str = Field(
        ...,
        min_length=1,
        description=(
            "Job description used "
            "for explanation generation."
        ),
    )

    @field_validator(
        "candidate_id",
        "job_description",
    )
    @classmethod
    def validate_non_empty(
        cls,
        value: str,
    ) -> str:
        if not value.strip():
            raise ValueError(
                "Field cannot be empty."
            )

        return value

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "C001",
                "job_description": (
                    "Backend Engineer with "
                    "Python and FastAPI."
                ),
            }
        }
    )


# ---------------------------------------------------------------------
# Response Schemas
# ---------------------------------------------------------------------


class CandidateScoreResponse(
    TalentMatchBaseModel
):
    """
    Candidate ranking score response.
    """

    candidate_id: str = Field(
        ...,
        description="Candidate ID.",
    )

    final_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Final recruiter ranking score."
        ),
    )

    semantic_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Semantic relevance score."
        ),
    )

    skill_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Skill matching score."
        ),
    )

    experience_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Experience matching score."
        ),
    )

    behavior_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Behavior score."
        ),
    )

    integrity_score: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Integrity score."
        ),
    )

    rank: int = Field(
        ...,
        ge=1,
        description=(
            "Candidate ranking position."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "C001",
                "final_score": 94.6,
                "semantic_score": 95.0,
                "skill_score": 92.0,
                "experience_score": 90.0,
                "behavior_score": 96.0,
                "integrity_score": 97.0,
                "rank": 1,
            }
        }
    )


class CandidateValidationResponse(
    TalentMatchBaseModel
):
    """
    Validation and integrity response.
    """

    profile_validation_score: float = (
        Field(
            ...,
            ge=0,
            le=100,
            description=(
                "Profile validation score."
            ),
        )
    )

    anomaly_risk: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Anomaly risk score."
        ),
    )

    honeypot_risk: float = Field(
        ...,
        ge=0,
        le=100,
        description=(
            "Honeypot/fraud risk score."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "profile_validation_score": 92,
                "anomaly_risk": 8,
                "honeypot_risk": 5,
            }
        }
    )


class CandidateExplanationResponse(
    TalentMatchBaseModel
):
    """
    Candidate explanation response.
    """

    candidate_id: str = Field(
        ...,
        description="Candidate ID.",
    )

    summary: str = Field(
        ...,
        description=(
            "High-level candidate summary."
        ),
    )

    strengths: List[str] = Field(
        default_factory=list,
        description=(
            "Candidate strengths."
        ),
    )

    weaknesses: List[str] = Field(
        default_factory=list,
        description=(
            "Candidate weaknesses."
        ),
    )

    recommendations: List[str] = Field(
        default_factory=list,
        description=(
            "Recruiter recommendations."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "C001",
                "summary": (
                    "Strong backend engineer "
                    "with cloud experience."
                ),
                "strengths": [
                    "Python",
                    "AWS",
                    "FastAPI",
                ],
                "weaknesses": [
                    "Limited Kubernetes experience"
                ],
                "recommendations": [
                    (
                        "Proceed to technical "
                        "interview."
                    )
                ],
            }
        }
    )


class RankingResponse(
    TalentMatchBaseModel
):
    """
    Ranking API response.
    """

    total_candidates: int = Field(
        ...,
        ge=0,
        description=(
            "Total ranked candidates."
        ),
    )

    ranked_candidates: List[
        CandidateScoreResponse
    ] = Field(
        default_factory=list,
        description=(
            "Ranked candidate list."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "total_candidates": 250,
                "ranked_candidates": [
                    {
                        "candidate_id": "C001",
                        "final_score": 95.2,
                        "semantic_score": 96.0,
                        "skill_score": 94.0,
                        "experience_score": 91.0,
                        "behavior_score": 93.0,
                        "integrity_score": 98.0,
                        "rank": 1,
                    }
                ],
            }
        }
    )


class SearchResultItem(
    TalentMatchBaseModel
):
    """
    Individual semantic search result.
    """

    candidate_id: str = Field(
        ...,
        description="Candidate ID.",
    )

    similarity_score: float = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "Cosine similarity score."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "candidate_id": "C001",
                "similarity_score": 0.93,
            }
        }
    )


class SearchResponse(
    TalentMatchBaseModel
):
    """
    Candidate search response.
    """

    query: str = Field(
        ...,
        description=(
            "Search query."
        ),
    )

    results: List[
        SearchResultItem
    ] = Field(
        default_factory=list,
        description=(
            "Semantic search results."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "query": (
                    "Senior Backend Engineer"
                ),
                "results": [
                    {
                        "candidate_id": "C001",
                        "similarity_score": 0.94,
                    },
                    {
                        "candidate_id": "C015",
                        "similarity_score": 0.91,
                    },
                ],
            }
        }
    )
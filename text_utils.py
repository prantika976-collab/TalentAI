"""
app/utils/text_utils.py

Centralized text processing utilities for the TalentMatch AI Candidate Ranking
System.

This module provides production-grade NLP and text processing functionality
used across:

- skill_extractor.py
- jd_agent.py
- candidate_agent.py
- semantic_search.py
- embedding_generator.py

Features
--------
- Text cleaning and normalization
- Tokenization utilities
- Skill normalization and deduplication
- Keyword extraction and frequency analysis
- Similarity calculations
- Resume/JD information extraction
- Validation utilities
- Text statistics
- Deterministic behavior
- Structured logging
- Full type hints

Python Version
--------------
3.11+

Dependencies
------------
- Standard Library
- numpy
"""

from __future__ import annotations
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Dict, Set, Sequence

try:
    from logger import get_logger

    logger = get_logger(__name__)

except Exception:
    
    logger = logging.getLogger(__name__)

# ============================================================================
# Exceptions
# ============================================================================


class TextUtilsError(Exception):
    """Base exception for text utility errors."""


class InvalidTextError(TextUtilsError):
    """Raised when text input is invalid."""


# ============================================================================
# Dataclasses
# ============================================================================


@dataclass(slots=True)
class TextStatistics:
    """
    Text statistics container.

    Attributes
    ----------
    word_count : int
        Number of words.
    character_count : int
        Number of characters.
    sentence_count : int
        Number of sentences.
    vocabulary_richness : float
        Unique words / total words.
    """

    word_count: int
    character_count: int
    sentence_count: int
    vocabulary_richness: float


# ============================================================================
# Constants
# ============================================================================


STOP_WORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "for", "with",
    "to", "of", "in", "on", "at", "by", "from", "is",
    "are", "was", "were", "be", "been", "being", "that",
    "this", "these", "those", "as", "it", "its", "into",
    "about", "over", "under", "through", "using", "use",
    "looking", "required", "preferred", "experience",
    "candidate", "role", "position", "job"
}

SKILL_ALIASES: Dict[str, str] = {
    "py": "python",
    "python3": "python",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "pg": "postgresql",
    "k8s": "kubernetes",
    "aws cloud": "aws",
    "amazon web services": "aws",
    "js": "javascript",
    "node": "node.js",
    "nodejs": "node.js",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "tf": "tensorflow",
}

EDUCATION_KEYWORDS = {
    "bachelor",
    "bachelors",
    "master",
    "masters",
    "phd",
    "doctorate",
    "degree",
    "b.tech",
    "m.tech",
    "mba",
    "bsc",
    "msc",
    "computer science",
    "engineering",
}

CERTIFICATION_KEYWORDS = {
    "aws certified",
    "azure certified",
    "gcp certified",
    "pmp",
    "scrum master",
    "cissp",
    "ccna",
    "cka",
    "ckad",
    "oracle certified",
    "salesforce certified",
}

LOCATION_KEYWORDS = {
    "new york",
    "london",
    "bangalore",
    "bengaluru",
    "mumbai",
    "delhi",
    "hyderabad",
    "pune",
    "san francisco",
    "singapore",
    "remote",
    "india",
    "usa",
    "uk",
}


# ============================================================================
# Text Cleaning Utilities
# ============================================================================


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode text.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    return re.sub(r"\s+", " ", text).strip()


def remove_extra_punctuation(text: str) -> str:
    """
    Remove repeated punctuation.

    Examples
    --------
    !!! -> !
    ??? -> ?
    """
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    return text


def clean_text(
    text: str,
    lowercase: bool = True,
    remove_punctuation_noise: bool = True
) -> str:
    """
    Clean and normalize text.

    Parameters
    ----------
    text : str
    lowercase : bool
    remove_punctuation_noise : bool

    Returns
    -------
    str
    """
    if not isinstance(text, str):
        raise InvalidTextError("Input text must be a string.")

    text = normalize_unicode(text)

    if remove_punctuation_noise:
        text = remove_extra_punctuation(text)

    text = normalize_whitespace(text)

    if lowercase:
        text = text.lower()

    return text


def sanitize_text(text: str) -> str:
    """
    Safely sanitize text.

    Parameters
    ----------
    text : str

    Returns
    -------
    str
    """
    text = clean_text(text)
    text = re.sub(r"[^\w\s\-\+\.#/]", " ", text)
    return normalize_whitespace(text)


# ============================================================================
# Tokenization
# ============================================================================
def normalize_token(token: str) -> str:
    """
    Normalize token.

    Removes leading/trailing punctuation
    while preserving technical symbols.
    """
    return token.strip(".,!?;:()[]{}\"'")


def word_tokenize(
    text: str,
    remove_stopwords: bool = False
) -> List[str]:
    """
    Tokenize text into words.

    Parameters
    ----------
    text : str
    remove_stopwords : bool

    Returns
    -------
    List[str]
    """
    text = sanitize_text(text)

    tokens = [
    normalize_token(token)
    for token in re.findall(
        r"[a-zA-Z0-9+#/-]+",
        text
    )
    ]

    tokens = [token for token in tokens if token]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    return tokens

    


def sentence_tokenize(text: str) -> List[str]:
    """
    Tokenize text into sentences.

    Parameters
    ----------
    text : str

    Returns
    -------
    List[str]
    """
    text = normalize_whitespace(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [s.strip() for s in sentences if s.strip()]


# ============================================================================
# Skill Utilities
# ============================================================================


def normalize_skill(skill: str) -> str:
    """
    Normalize a skill name.

    Parameters
    ----------
    skill : str

    Returns
    -------
    str
    """
    skill = clean_text(skill)

    if skill in SKILL_ALIASES:
        return SKILL_ALIASES[skill]

    return skill


def deduplicate_skills(skills: Sequence[str]) -> List[str]:
    """
    Deduplicate and normalize skills.

    Parameters
    ----------
    skills : Sequence[str]

    Returns
    -------
    List[str]
    """
    normalized = {normalize_skill(skill) for skill in skills if skill}
    return sorted(normalized)


def canonicalize_skills(skills: Sequence[str]) -> List[str]:
    """
    Canonicalize skill list.

    Parameters
    ----------
    skills : Sequence[str]

    Returns
    -------
    List[str]
    """
    return deduplicate_skills(skills)


# ============================================================================
# Keyword Utilities
# ============================================================================


def extract_keywords(
    text: str,
    top_k: int = 20
) -> List[str]:
    """
    Extract keywords by frequency.

    Parameters
    ----------
    text : str
    top_k : int

    Returns
    -------
    List[str]
    """
    tokens = word_tokenize(text, remove_stopwords=True)

    frequencies = Counter(tokens)

    return [
        token
        for token, _ in frequencies.most_common(top_k)
    ]


def keyword_frequencies(text: str) -> Dict[str, int]:
    """
    Compute keyword frequencies.

    Parameters
    ----------
    text : str

    Returns
    -------
    Dict[str, int]
    """
    return dict(
        Counter(word_tokenize(text, remove_stopwords=True))
    )


def generate_ngrams(
    tokens: Sequence[str],
    n: int
) -> List[str]:
    """
    Generate n-grams.

    Parameters
    ----------
    tokens : Sequence[str]
    n : int

    Returns
    -------
    List[str]
    """
    if n <= 0:
        return []

    return [
        " ".join(tokens[i:i + n])
        for i in range(len(tokens) - n + 1)
    ]


def keyword_overlap(
    keywords_a: Iterable[str],
    keywords_b: Iterable[str]
) -> float:
    """
    Compute keyword overlap ratio.

    Returns
    -------
    float
        0-1
    """
    set_a = set(keywords_a)
    set_b = set(keywords_b)

    if not set_a:
        return 0.0

    return len(set_a & set_b) / len(set_a)


# ============================================================================
# Similarity Helpers
# ============================================================================


def jaccard_similarity(
    tokens_a: Iterable[str],
    tokens_b: Iterable[str]
) -> float:
    """
    Jaccard similarity.

    Returns
    -------
    float
    """
    set_a = set(tokens_a)
    set_b = set(tokens_b)

    union = set_a | set_b

    if not union:
        return 0.0

    return len(set_a & set_b) / len(union)


def token_overlap_ratio(
    tokens_a: Iterable[str],
    tokens_b: Iterable[str]
) -> float:
    """
    Token overlap ratio.

    Returns
    -------
    float
    """
    set_a = set(tokens_a)
    set_b = set(tokens_b)

    if not set_a:
        return 0.0

    return len(set_a & set_b) / len(set_a)


def keyword_coverage(
    required_keywords: Iterable[str],
    text: str
) -> float:
    """
    Compute keyword coverage.

    Returns
    -------
    float
        0-1
    """
    cleaned_text = clean_text(text)

    required = {
    clean_text(keyword)
    for keyword in required_keywords
    }

    if not required:
        return 0.0

    matched = sum(
    1
    for keyword in required
    if keyword in cleaned_text
    )

    return matched / len(required)


# ============================================================================
# Resume/JD Helpers
# ============================================================================


def extract_years_of_experience(text: str) -> List[float]:
    """
    Extract experience mentions from text.

    Supported examples
    ------------------
    3 years
    5+ years
    3-5 years
    3 to 5 years
    minimum 7 years
    at least 4 years

    Returns
    -------
    List[float]
        Extracted experience values.
        For ranges, returns the upper bound.
    """

    text = text.lower()

    experience_values: List[float] = []

    # ------------------------------------------------------------------
    # Range patterns
    # ------------------------------------------------------------------

    range_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)",
        text,
    )

    for _, upper in range_matches:
        experience_values.append(float(upper))

    # ------------------------------------------------------------------
    # Single value patterns
    # ------------------------------------------------------------------

    single_matches = re.findall(
        r"(?:minimum\s+|at\s+least\s+)?"
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
        text,
    )

    experience_values.extend(
        float(value)
        for value in single_matches
    )

    return sorted(set(experience_values))

def detect_education_keywords(text: str) -> List[str]:
    """
    Detect education keywords.

    Returns
    -------
    List[str]
    """
    text = clean_text(text)

    return sorted(
        keyword
        for keyword in EDUCATION_KEYWORDS
        if keyword in text
    )


def detect_certification_keywords(text: str) -> List[str]:
    """
    Detect certification keywords.

    Returns
    -------
    List[str]
    """
    text = clean_text(text)

    return sorted(
        keyword
        for keyword in CERTIFICATION_KEYWORDS
        if keyword in text
    )


def detect_location_mentions(text: str) -> List[str]:
    """
    Detect location mentions.

    Returns
    -------
    List[str]
    """
    text = clean_text(text)

    return sorted(
        location
        for location in LOCATION_KEYWORDS
        if location in text
    )


# ============================================================================
# Validation Utilities
# ============================================================================


def is_empty_text(text: str | None) -> bool:
    """
    Check if text is empty.

    Returns
    -------
    bool
    """
    return not text or not text.strip()


def passes_minimum_quality(
    text: str,
    min_words: int = 5
) -> bool:
    """
    Minimum text quality check.

    Returns
    -------
    bool
    """
    return len(word_tokenize(text)) >= min_words


def repeated_token_ratio(text: str) -> float:
    """
    Compute repeated token ratio.

    Returns
    -------
    float
    """
    tokens = word_tokenize(text)

    if not tokens:
        return 0.0

    frequencies = Counter(tokens)

    repeated = sum(
        count - 1
        for count in frequencies.values()
        if count > 1
    )

    return repeated / len(tokens)


def excessive_duplication_detected(
    text: str,
    threshold: float = 0.4
) -> bool:
    """
    Detect excessive duplication.

    Returns
    -------
    bool
    """
    return repeated_token_ratio(text) > threshold


# ============================================================================
# Statistics Helpers
# ============================================================================


def get_text_statistics(text: str) -> TextStatistics:
    """
    Generate text statistics.

    Parameters
    ----------
    text : str

    Returns
    -------
    TextStatistics
    """
    words = word_tokenize(text)
    unique_words = set(words)

    richness = (
        len(unique_words) / len(words)
        if words
        else 0.0
    )

    return TextStatistics(
        word_count=len(words),
        character_count=len(text),
        sentence_count=len(sentence_tokenize(text)),
        vocabulary_richness=round(richness, 4),
    )

__all__ = [
    "TextStatistics",
    "clean_text",
    "sanitize_text",
    "word_tokenize",
    "sentence_tokenize",
    "normalize_skill",
    "canonicalize_skills",
    "extract_keywords",
    "keyword_frequencies",
    "generate_ngrams",
    "keyword_overlap",
    "jaccard_similarity",
    "token_overlap_ratio",
    "keyword_coverage",
    "extract_years_of_experience",
    "detect_education_keywords",
    "detect_certification_keywords",
    "detect_location_mentions",
    "is_empty_text",
    "passes_minimum_quality",
    "repeated_token_ratio",
    "excessive_duplication_detected",
    "get_text_statistics",
]

# ============================================================================
# Main Demonstration
# ============================================================================


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    sample_text = """
    Senior Backend Engineer with 8+ years of experience in Python,
    FastAPI, PostgreSQL, AWS and Kubernetes. AWS Certified Solutions
    Architect. Based in Bangalore.
    """

    print("\n=== CLEANING ===")
    print(clean_text(sample_text))

    print("\n=== TOKENS ===")
    print(word_tokenize(sample_text))

    print("\n=== KEYWORDS ===")
    print(extract_keywords(sample_text))

    print("\n=== EXPERIENCE ===")
    print(extract_years_of_experience(sample_text))

    print("\n=== EDUCATION ===")
    print(detect_education_keywords(sample_text))

    print("\n=== CERTIFICATIONS ===")
    print(detect_certification_keywords(sample_text))

    print("\n=== LOCATIONS ===")
    print(detect_location_mentions(sample_text))

    print("\n=== SKILLS ===")
    skills = [
        "Python",
        "PYTHON",
        "Postgres",
        "K8s",
        "Machine Learning",
    ]
    print(canonicalize_skills(skills))

    print("\n=== SIMILARITY ===")
    jd = "Python AWS Kubernetes FastAPI"
    resume = "Python FastAPI AWS PostgreSQL Kubernetes"

    print(
        "Jaccard:",
        round(
            jaccard_similarity(
                word_tokenize(jd),
                word_tokenize(resume)
            ),
            3
        )
    )

    print("\n=== VALIDATION ===")
    print(
        "Repeated Ratio:",
        repeated_token_ratio(
            "python python python aws aws kubernetes"
        )
    )

    print("\n=== STATISTICS ===")
    stats = get_text_statistics(sample_text)
    print(stats)

    print("\n=== KEYWORD FREQUENCIES ===")
    print(keyword_frequencies(sample_text))

    print("\n=== NGRAMS ===")
    print(
        generate_ngrams(
            word_tokenize("python fastapi aws kubernetes"),
            2
        )
    )

    print("\n=== DONE ===")
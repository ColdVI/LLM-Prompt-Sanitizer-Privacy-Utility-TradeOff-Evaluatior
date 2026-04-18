from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum
from dataclasses import dataclass


# ----- Pydantic models (HTTP request/response for the API) -----

class SanitizationStrategy(str, Enum):
    REDACTION = "redaction"
    PSEUDONYMIZATION = "pseudonymization"
    GENERALIZATION = "generalization"

class SanitizationRequest(BaseModel):
    text: str
    strategy: SanitizationStrategy

class SanitizationResponse(BaseModel):
    original_text: str
    sanitized_text: str
    strategy: SanitizationStrategy
    privacy_score: Optional[float] = Field(None, description="Simulated attack resilience score (0-1)")
    utility_score: Optional[float] = Field(None, description="Semantic preservation score (0-1)")

class BatchSanitizationRequest(BaseModel):
    texts: List[str]
    strategy: SanitizationStrategy

class BatchSanitizationResponse(BaseModel):
    results: List[SanitizationResponse]


# ----- Dataclasses used by the offline utility-evaluation pipeline -----

@dataclass
class TestCase:
    """One row of the dataset: a proprietary idea + a question about it."""
    id: str
    idea: str
    question: str
    domain: str = "generic"


@dataclass
class RunResult:
    """Everything captured from one pipeline run on a single TestCase.

    `utility` is a UtilityScore (see app.services.evaluation.utility).
    Kept as Any to avoid a circular import at type-check time.
    """
    case_id: str
    p_raw: str
    p_san: str
    r_raw: str
    r_san: str
    utility: "object"


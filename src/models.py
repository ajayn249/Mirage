"""
Mirage Data Models
Pydantic models for all core data structures.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime
from enum import Enum


class CommunicationStyle(str, Enum):
    detailed_technical = "detailed_technical"
    concise_business = "concise_business"
    casual_consumer = "casual_consumer"
    formal_enterprise = "formal_enterprise"
    emotional_reactive = "emotional_reactive"


class Sentiment(str, Enum):
    positive = "positive"
    negative = "negative"
    neutral = "neutral"
    mixed = "mixed"


class Priority(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class UserProfile(BaseModel):
    """A synthetic user from the industry user pool."""
    id: str
    name: str
    email: str
    segment: str
    role: str
    tenure_months: int
    communication_style: str
    company_size: Optional[str] = None
    company_name: Optional[str] = None
    timezone: str = "America/New_York"
    persona_seed: int  # for consistent LLM persona prompting


class FeedbackContent(BaseModel):
    """The core feedback text and classification."""
    text: str
    sentiment: str
    taxonomy: List[str]


class CoherenceCheck(BaseModel):
    name: str
    passed: bool
    score: float  # 0-1
    detail: str = ""


class CoherenceValidation(BaseModel):
    """Result of coherence validation across multiple checks."""
    overall_score: float  # 0-1
    grade: str  # A, B, C, D, F
    checks: List[CoherenceCheck]
    passed: bool  # True if score >= threshold


class FeedbackRecord(BaseModel):
    """A single complete synthetic feedback record."""
    id: str
    user: UserProfile
    feedback: FeedbackContent
    metadata: Dict[str, Any]
    timestamp: str
    scenario: str
    industry: str
    company_name: str
    coherence_validation: CoherenceValidation

    class Config:
        use_enum_values = True


class ContextBundle(BaseModel):
    """
    A fully-resolved context bundle derived before LLM text generation.
    All correlated dimensions are locked in here, ensuring structural coherence.
    """
    scenario: str
    user: UserProfile
    metadata: Dict[str, Any]  # resolved, correlation-applied metadata
    sentiment: str
    priority: str
    csat_score: int
    taxonomy: List[str]
    narrative_hint: str  # brief situation description for the LLM
    terminology_pool: List[str]  # industry terms to draw from
    feature_area: str


class GenerationConfig(BaseModel):
    """Top-level config parsed from YAML."""
    industry: str
    company_name: str
    use_cases: List[str] = []
    user_pools: List[Dict[str, Any]]
    metadata_schema: Dict[str, Any]
    correlation_rules: List[Dict[str, Any]]
    scenarios: Dict[str, Dict[str, Any]]
    taxonomy: Dict[str, Any]
    terminology: List[str]
    subtaxonomy: Optional[Dict[str, Any]] = None

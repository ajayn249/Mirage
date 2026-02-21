"""
Mirage Coherence Validator
Multi-dimensional coherence scoring for synthetic feedback records.

Each check returns a CoherenceCheck with a 0-1 score and a detail string.
The overall score is a weighted average; records below threshold are flagged.
"""

import re
from typing import List, Dict, Any

from .models import (
    CoherenceCheck,
    CoherenceValidation,
    ContextBundle,
    FeedbackContent,
)


# ---------------------------------------------------------------------------
# Sentiment keyword dictionaries
# ---------------------------------------------------------------------------

_NEGATIVE_MARKERS = [
    r"\b(broken|bug|crash|fail|error|wrong|awful|terrible|horrible|frustrated|"
    r"useless|garbage|disappointed|unacceptable|disgusting|wasted|lost|missing|"
    r"never|can'?t|won'?t|doesn'?t|didn'?t|isn'?t|wasn'?t|outrage|furious|"
    r"angry|angry|cancel|churn|leaving|left|switched|switching|downgrade|refund|"
    r"ruined|worst|hate|pathetic|escalate|escalation|lawsuit|breach|violation)\b"
]

_POSITIVE_MARKERS = [
    r"\b(love|great|excellent|amazing|fantastic|wonderful|perfect|best|smooth|"
    r"easy|fast|intuitive|brilliant|superb|highly recommend|impressed|delighted|"
    r"happy|thrilled|satisfied|helpful|awesome|outstanding|flawless|seamless|"
    r"top-?notch|incredible|exceeded|exceeded expectations)\b"
]

_NEUTRAL_MARKERS = [
    r"\b(suggest|consider|perhaps|would be nice|feature request|it would help|"
    r"wondering|curious|noticed|seems like|might want to|could improve|"
    r"thinking about|idea|feedback|thoughts)\b"
]

# Communication style markers
_STYLE_PATTERNS = {
    "detailed_technical": [
        r"\b(API|latency|throughput|caching|endpoint|regression|integration|"
        r"infrastructure|configuration|performance|memory|CPU|bandwidth|pipeline|"
        r"webhook|SDK|OAuth|SLA|uptime|incident|postmortem|root cause|stack trace|"
        r"debugging|profiling|bitrate|buffer|streaming quality|architecture|"
        r"optimization|error rate|bottleneck|technical|operational|production|"
        r"workflow|implementation|sync layer|data layer|advanced|feature request|"
        r"proactively|mitigate|significantly|functionality|critically)\b",
    ],
    "concise_business": [
        r"\b(ROI|KPI|metric|dashboard|report|team|workflow|productivity|"
        r"efficiency|onboarding|adoption|stakeholder|budget|contract|renewal|"
        r"implementation|deployment|rollout|milestone|objective|initiative)\b",
    ],
    "casual_consumer": [
        r"\b(just|really|totally|super|kinda|yeah|omg|literally|honestly|"
        r"btw|idk|ngl|tbh|fwiw|lol|ugh|love it|hate it|hate when|"
        r"every time|every single|can you|please)\b",
    ],
    "formal_enterprise": [
        r"\b(pursuant|herein|aforementioned|contractual|obligation|liability|"
        r"compliance|regulatory|enterprise-grade|critical business|"
        r"production environment|service agreement|escalation path|"
        r"executive team|C-suite|board|audit)\b",
    ],
    "emotional_reactive": [
        r"\b(I'?m so|so frustrated|can't believe|this is ridiculous|"
        r"completely|absolutely|devastated|thrilled|ecstatic|heartbroken|"
        r"really upset|makes me|feeling|feel like|not okay|unacceptable|"
        r"personally|for me|my experience)\b",
    ],
}

# Priority / urgency markers
_URGENCY_PATTERNS = {
    "critical": [
        r"\b(immediately|urgent|critical|blocking|production down|cannot work|"
        r"losing customers|revenue impact|data loss|security breach|outage|"
        r"escalate|ASAP|right now|now|emergency|demand|cannot tolerate|"
        r"unacceptable|disruption|impedes|halt|permanent resolution|"
        r"operational disruption|active.?ly|intolerable|must be fixed)\b",
    ],
    "high": [
        r"\b(important|seriously|significant|major|considerable|priority|"
        r"need to fix|need this fixed|time sensitive|soon|quickly|pressing|"
        r"actively impeding|cannot be ignored|requires attention|serious issue|"
        r"frequent|persistent|recurring|consistently|multiple times)\b",
    ],
    "medium": [
        r"\b(would appreciate|would help|would be great|looking forward|"
        r"when possible|next sprint|roadmap|relatively|somewhat|"
        r"I'd love|propose|I'd like|feature request|enhance|improve|"
        r"gap|missing|lacks|could be better)\b",
    ],
    "low": [
        r"\b(nice to have|minor|small thing|whenever|no rush|minor point|"
        r"could potentially|suggestion|idea|brainstorm|love|great|"
        r"positive feedback|well done|excellent|impressed|appreciate)\b",
    ],
}


def _count_matches(text: str, patterns: List[str]) -> int:
    count = 0
    text_lower = text.lower()
    for pattern in patterns:
        count += len(re.findall(pattern, text_lower, re.IGNORECASE))
    return count


# ---------------------------------------------------------------------------
# Individual Checks
# ---------------------------------------------------------------------------

def check_sentiment_csat_match(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """CSAT score should match sentiment of the feedback text."""
    csat = context.csat_score
    declared_sentiment = context.sentiment
    text = feedback.text

    neg_score = _count_matches(text, _NEGATIVE_MARKERS)
    pos_score = _count_matches(text, _POSITIVE_MARKERS)
    neu_score = _count_matches(text, _NEUTRAL_MARKERS)

    # Infer text sentiment
    if neg_score > pos_score + neu_score:
        inferred = "negative"
    elif pos_score > neg_score + neu_score:
        inferred = "positive"
    elif neu_score > 0:
        inferred = "neutral"
    else:
        inferred = "mixed"

    # Check CSAT range vs sentiment
    csat_sentiment_map = {
        (1, 2): "negative",
        (3, 3): "neutral",
        (4, 5): "positive",
    }
    expected_from_csat = next(
        (v for (lo, hi), v in csat_sentiment_map.items() if lo <= csat <= hi),
        "mixed",
    )

    # Score: does declared match expected? does text match declared?
    # CSAT=3 is the boundary — accept neutral OR negative (frustrated but not furious)
    declared_matches_csat = (declared_sentiment == expected_from_csat) or (
        declared_sentiment == "mixed" and expected_from_csat in ("neutral", "negative")
    ) or (csat == 3 and declared_sentiment in ("neutral", "negative", "mixed"))
    text_matches_declared = (inferred == declared_sentiment) or (
        declared_sentiment == "mixed" and inferred in ("neutral", "negative", "positive")
    )

    if declared_matches_csat and text_matches_declared:
        score = 1.0
    elif declared_matches_csat or text_matches_declared:
        score = 0.6
    else:
        score = 0.2

    return CoherenceCheck(
        name="sentiment_csat_match",
        passed=score >= 0.6,
        score=score,
        detail=(
            f"CSAT={csat} expects '{expected_from_csat}', "
            f"declared='{declared_sentiment}', text inferred='{inferred}' "
            f"(neg={neg_score}, pos={pos_score}, neu={neu_score})"
        ),
    )


def check_industry_terminology(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Feedback should contain at least some industry-specific terms."""
    text = feedback.text.lower()
    matched = [t for t in context.terminology_pool if t.lower() in text]
    ratio = len(matched) / max(len(context.terminology_pool), 1)
    score = min(1.0, ratio * 10)  # 1 term = 10% of pool → score 1.0 if ≥10%

    return CoherenceCheck(
        name="industry_terminology",
        passed=len(matched) >= 1,
        score=score,
        detail=f"Matched {len(matched)} terms from pool of {len(context.terminology_pool)}: {matched[:5]}",
    )


def check_user_style_match(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Feedback language should match the user's communication style."""
    style = context.user.communication_style
    patterns = _STYLE_PATTERNS.get(style, [])
    if not patterns:
        return CoherenceCheck(
            name="user_style_match",
            passed=True,
            score=0.8,
            detail=f"No style patterns for '{style}', skipping.",
        )

    matches = _count_matches(feedback.text, patterns)
    score = min(1.0, matches / 2)  # 2 style markers → full score

    return CoherenceCheck(
        name="user_style_match",
        passed=score >= 0.3,
        score=score,
        detail=f"Style '{style}': {matches} style marker(s) found",
    )


def check_taxonomy_content_match(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Taxonomy should be reflected in feedback content."""
    text = feedback.text.lower()
    taxonomy_terms = []
    for t in feedback.taxonomy:
        # extract leaf nodes from taxonomy paths like "Product > Playlists > Sync"
        parts = [p.strip().lower() for p in t.split(">")]
        taxonomy_terms.extend(parts)

    matched = [term for term in taxonomy_terms if term in text]
    score = min(1.0, len(matched) / max(len(taxonomy_terms), 1))

    return CoherenceCheck(
        name="taxonomy_content_match",
        passed=len(matched) >= 1 or len(taxonomy_terms) == 0,
        score=score if taxonomy_terms else 0.8,
        detail=f"Taxonomy terms: {taxonomy_terms[:4]}, matched in text: {matched[:4]}",
    )


def check_priority_urgency_match(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Priority level should match urgency of language in feedback."""
    priority = context.priority
    text = feedback.text

    # Check matching priority patterns
    match_count = _count_matches(text, _URGENCY_PATTERNS.get(priority, []))

    # Critical should have more urgency markers than low
    if priority in ("critical", "high"):
        score = min(1.0, match_count / 2)
    elif priority == "medium":
        score = 0.7 if match_count >= 1 else 0.5
    else:  # low
        # Low priority should NOT have critical markers
        critical_markers = _count_matches(text, _URGENCY_PATTERNS["critical"])
        score = 0.9 if critical_markers == 0 else 0.3

    return CoherenceCheck(
        name="priority_urgency_match",
        passed=score >= 0.4,
        score=score,
        detail=f"Priority '{priority}': {match_count} urgency marker(s) matched",
    )


def check_feature_area_relevance(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Feedback text should reference the feature area."""
    area = context.feature_area.lower().replace("_", " ")
    text = feedback.text.lower()

    # Check both exact area name and common synonyms
    direct_match = area in text
    # Partial: any token from the area name
    token_match = any(token in text for token in area.split() if len(token) > 3)

    if direct_match:
        score = 1.0
    elif token_match:
        score = 0.7
    else:
        score = 0.3

    return CoherenceCheck(
        name="feature_area_relevance",
        passed=direct_match or token_match,
        score=score,
        detail=f"Feature area '{area}': direct={direct_match}, token={token_match}",
    )


def check_scenario_consistency(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceCheck:
    """Feedback should be consistent with the scenario type."""
    scenario = context.scenario
    text = feedback.text.lower()

    scenario_signals = {
        "angry_enterprise": _NEGATIVE_MARKERS + [r"\b(escalate|management|contract|SLA|breach)\b"],
        "happy_trial":      _POSITIVE_MARKERS + [r"\b(trial|exploring|impressed|getting started|wow|excited)\b"],
        "churning_smb":     _NEGATIVE_MARKERS + [r"\b(cancel|canceling|leaving|competitor|switching|churning)\b"],
        "feature_request":  _NEUTRAL_MARKERS  + [r"\b(request|feature|add|build|wish|could|would|if only|idea)\b"],
        "support_crisis":   _NEGATIVE_MARKERS + [r"\b(same issue|still broken|again|multiple|not fixed|still|ticket)\b"],
        "general_complaint": _NEGATIVE_MARKERS,
        "positive_feedback": _POSITIVE_MARKERS,
    }

    patterns = scenario_signals.get(scenario, [])
    matches = _count_matches(text, patterns)
    score = min(1.0, matches / 2)

    return CoherenceCheck(
        name="scenario_consistency",
        passed=score >= 0.3,
        score=score,
        detail=f"Scenario '{scenario}': {matches} signal(s) found",
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

_CHECK_WEIGHTS = {
    "sentiment_csat_match":   0.30,
    "industry_terminology":   0.20,
    "user_style_match":       0.15,
    "taxonomy_content_match": 0.10,
    "priority_urgency_match": 0.10,
    "feature_area_relevance": 0.10,
    "scenario_consistency":   0.05,
}

_PASS_THRESHOLD = 0.60


def validate_coherence(
    feedback: FeedbackContent,
    context: ContextBundle,
) -> CoherenceValidation:
    """
    Run all coherence checks and compute a weighted overall score.
    """
    checks = [
        check_sentiment_csat_match(feedback, context),
        check_industry_terminology(feedback, context),
        check_user_style_match(feedback, context),
        check_taxonomy_content_match(feedback, context),
        check_priority_urgency_match(feedback, context),
        check_feature_area_relevance(feedback, context),
        check_scenario_consistency(feedback, context),
    ]

    # Weighted score
    overall = sum(
        _CHECK_WEIGHTS.get(c.name, 0.1) * c.score for c in checks
    )
    overall = round(overall, 3)

    if overall >= 0.85:
        grade = "A"
    elif overall >= 0.70:
        grade = "B"
    elif overall >= 0.55:
        grade = "C"
    elif overall >= 0.40:
        grade = "D"
    else:
        grade = "F"

    return CoherenceValidation(
        overall_score=overall,
        grade=grade,
        checks=checks,
        passed=overall >= _PASS_THRESHOLD,
    )

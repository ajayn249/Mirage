"""
Mirage Generation Orchestrator

Context-Bundle approach:
  1. Deterministically resolve ALL correlated metadata (CSAT, sentiment,
     priority, taxonomy, feature_area) from scenario + user + correlation rules.
  2. Build a ContextBundle that captures every dimension.
  3. Pass bundles to the LLM for text generation only.
  4. Validate coherence; retry failed records up to N times.

This ensures structural coherence even without LLM validation, because the
metadata is always internally consistent before text generation begins.
"""

import random
import uuid
import json
import os
from datetime import datetime
from typing import List, Optional, Dict, Any, Callable

import pytz

from .models import (
    GenerationConfig,
    UserProfile,
    FeedbackContent,
    FeedbackRecord,
    ContextBundle,
    CoherenceValidation,
)
from .config_loader import load_config
from .user_pool import generate_user_pool, sample_user
from .temporal import generate_timestamp
from .coherence import validate_coherence
from .llm_client import GeminiClient


# ---------------------------------------------------------------------------
# Metadata resolution helpers
# ---------------------------------------------------------------------------

def _weighted_choice(rng: random.Random, population: list, weights: list = None):
    if weights:
        return rng.choices(population, weights=weights, k=1)[0]
    return rng.choice(population)


def _resolve_enum_field(
    rng: random.Random,
    field_def: Dict[str, Any],
    overrides: Dict[str, Any] = None,
) -> Any:
    """Pick a value for an enum-type metadata field."""
    if overrides:
        return overrides
    values = field_def.get("values", [])
    weights = field_def.get("weights")
    if not values:
        return None
    return _weighted_choice(rng, values, weights)


def _resolve_int_field(
    rng: random.Random,
    field_def: Dict[str, Any],
    override_range: list = None,
) -> int:
    lo, hi = override_range if override_range else field_def.get("range", [1, 5])
    return rng.randint(lo, hi)


def _apply_correlation_rules(
    config: GenerationConfig,
    scenario: str,
    user: UserProfile,
    metadata: Dict[str, Any],
    rng: random.Random,
) -> Dict[str, Any]:
    """
    Apply scenario-level overrides from the scenarios config block.
    Returns updated metadata dict.
    """
    scenario_def = config.scenarios.get(scenario, {})

    # CSAT override from scenario
    csat_range = scenario_def.get("csat_range")
    if csat_range:
        metadata["csat_score"] = rng.randint(csat_range[0], csat_range[1])

    # Sentiment from scenario
    sentiment = scenario_def.get("sentiment")
    if isinstance(sentiment, list):
        sentiment = rng.choice(sentiment)
    if sentiment:
        metadata["sentiment"] = sentiment

    # Priority from scenario
    priority = scenario_def.get("priority")
    if priority:
        metadata["priority"] = priority

    # If priority not set, derive from CSAT
    if "priority" not in metadata or metadata["priority"] is None:
        csat = metadata.get("csat_score", 3)
        if csat <= 2:
            metadata["priority"] = rng.choice(["high", "critical"])
        elif csat == 3:
            metadata["priority"] = rng.choice(["medium", "low"])
        else:
            metadata["priority"] = "low"

    # If sentiment not set, derive from CSAT
    if "sentiment" not in metadata or metadata["sentiment"] is None:
        csat = metadata.get("csat_score", 3)
        if csat <= 2:
            metadata["sentiment"] = "negative"
        elif csat == 3:
            metadata["sentiment"] = rng.choice(["neutral", "mixed"])
        else:
            metadata["sentiment"] = "positive"

    return metadata


def _pick_taxonomy(
    config: GenerationConfig,
    feature_area: str,
    sentiment: str,
    rng: random.Random,
) -> List[str]:
    """
    Pick 1-2 taxonomy paths for this record based on feature area and sentiment.
    Falls back to root taxonomy if no subtaxonomy defined.
    """
    subtax = getattr(config, "subtaxonomy", None) or {}
    area_tax = subtax.get(feature_area, [])

    if area_tax:
        # Pick 1-2 paths from area-specific taxonomy
        count = rng.randint(1, min(2, len(area_tax)))
        return rng.sample(area_tax, count)

    # Fall back: pick from root taxonomy
    roots = config.taxonomy.get("roots", [])
    if roots:
        root = rng.choice(roots)
        return [f"{root} > {feature_area.replace('_', ' ').title()}"]

    return [feature_area.replace("_", " ").title()]


def _build_narrative_hint(
    scenario: str,
    feature_area: str,
    sentiment: str,
    csat: int,
    user: UserProfile,
    config: GenerationConfig,
) -> str:
    """
    Build a 1-sentence narrative seed to guide LLM text generation.
    """
    scenario_def = config.scenarios.get(scenario, {})
    desc = scenario_def.get("description", f"customer feedback about {feature_area}")
    area = feature_area.replace("_", " ")

    if csat <= 2:
        intensity = "serious"
    elif csat == 3:
        intensity = "moderate"
    else:
        intensity = "positive"

    return (
        f"A {user.segment} {user.role} with {user.tenure_months} months of tenure "
        f"is submitting {intensity} feedback about {area}. Context: {desc}."
    )


def build_context_bundle(
    config: GenerationConfig,
    user: UserProfile,
    scenario: str,
    rng: random.Random,
) -> ContextBundle:
    """
    Build a fully-resolved ContextBundle with all correlated dimensions locked in.
    This is the heart of the coherence guarantee.
    """
    schema = config.metadata_schema

    # --- Step 1: Pick raw metadata from schema ---
    metadata: Dict[str, Any] = {}
    for field_name, field_def in schema.items():
        ftype = field_def.get("type")
        if ftype == "enum":
            metadata[field_name] = _resolve_enum_field(rng, field_def)
        elif ftype == "int":
            metadata[field_name] = _resolve_int_field(rng, field_def)
        elif ftype == "bool":
            metadata[field_name] = rng.random() < field_def.get("probability", 0.5)
        else:
            metadata[field_name] = None

    # --- Step 2: Apply correlation rules (scenario overrides) ---
    metadata = _apply_correlation_rules(config, scenario, user, metadata, rng)

    csat_score = metadata.get("csat_score", 3)
    sentiment = metadata.get("sentiment", "neutral")
    priority = metadata.get("priority", "medium")

    # --- Step 3: Pick feature area ---
    feature_area_field = schema.get("feature_area", {})
    if scenario == "support_crisis" and "feature_area" in schema:
        # Crisis: pick a single area and reuse it (clustering)
        feature_area = rng.choice(feature_area_field.get("values", ["general"]))
    else:
        feature_area = metadata.get("feature_area") or rng.choice(
            feature_area_field.get("values", ["general"])
        )
    metadata["feature_area"] = feature_area

    # --- Step 4: Pick taxonomy ---
    taxonomy = _pick_taxonomy(config, feature_area, sentiment, rng)

    # --- Step 5: Narrative hint ---
    narrative = _build_narrative_hint(scenario, feature_area, sentiment, csat_score, user, config)

    return ContextBundle(
        scenario=scenario,
        user=user,
        metadata=metadata,
        sentiment=sentiment,
        priority=priority,
        csat_score=csat_score,
        taxonomy=taxonomy,
        narrative_hint=narrative,
        terminology_pool=config.terminology,
        feature_area=feature_area,
    )


# ---------------------------------------------------------------------------
# Main Generator
# ---------------------------------------------------------------------------

class MirageGenerator:
    """
    Main synthetic data generator.

    Usage:
        gen = MirageGenerator(config, llm_client)
        records = gen.generate(count=100, seed=42)
    """

    def __init__(
        self,
        config: GenerationConfig,
        llm_client: Optional[GeminiClient] = None,
        max_coherence_retries: int = 2,
        coherence_threshold: float = 0.55,
    ):
        self.config = config
        self.llm = llm_client or GeminiClient()
        self.max_retries = max_coherence_retries
        self.coherence_threshold = coherence_threshold

    def _pick_scenario(self, rng: random.Random) -> str:
        scenarios = list(self.config.scenarios.keys())
        weights = [
            self.config.scenarios[s].get("weight", 1.0 / len(scenarios))
            for s in scenarios
        ]
        return rng.choices(scenarios, weights=weights, k=1)[0]

    def generate(
        self,
        count: int = 100,
        seed: int = 42,
        window_days: int = 90,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        force_scenario: Optional[str] = None,
    ) -> List[FeedbackRecord]:
        """
        Generate `count` synthetic feedback records.

        Args:
            count: Number of records to generate.
            seed: Random seed for reproducibility.
            window_days: Time window for timestamp distribution.
            progress_callback: Optional callback(done, total) for progress tracking.
            force_scenario: If set, all records will use this scenario.

        Returns:
            List of FeedbackRecord objects.
        """
        rng = random.Random(seed)
        pool_seed = seed * 31 + 7
        user_pool = generate_user_pool(self.config, pool_size=500, seed=pool_seed)

        # --- Phase 1: Build all context bundles deterministically ---
        bundles: List[ContextBundle] = []
        for i in range(count):
            scenario = force_scenario or self._pick_scenario(rng)
            scenario_def = self.config.scenarios.get(scenario, {})

            # Segment preference from scenario
            segment_hint = scenario_def.get("preferred_segment")
            user = sample_user(user_pool, rng, segment_filter=segment_hint)

            bundle = build_context_bundle(self.config, user, scenario, rng)
            bundles.append(bundle)

        # --- Phase 2: Generate feedback texts via LLM (batched) ---
        texts = self.llm.generate_all(
            bundles,
            progress_callback=progress_callback,
        )

        # --- Phase 3: Assemble records with coherence validation ---
        records: List[FeedbackRecord] = []
        for i, (bundle, text) in enumerate(zip(bundles, texts)):
            # Retry loop for coherence
            final_text = text
            final_bundle = bundle
            validation = None

            for attempt in range(self.max_retries + 1):
                feedback = FeedbackContent(
                    text=final_text,
                    sentiment=final_bundle.sentiment,
                    taxonomy=final_bundle.taxonomy,
                )
                validation = validate_coherence(feedback, final_bundle)

                if validation.passed or attempt == self.max_retries:
                    break

                # Retry: regenerate text for this single record
                if self.llm.available:
                    retry_texts = self.llm.generate_batch([final_bundle])
                    final_text = retry_texts[0] if retry_texts else final_text

            # Assemble final FeedbackContent
            final_feedback = FeedbackContent(
                text=final_text,
                sentiment=final_bundle.sentiment,
                taxonomy=final_bundle.taxonomy,
            )

            ts = generate_timestamp(
                rng=rng,
                window_days=window_days,
                timezone_str=bundle.user.timezone,
                scenario=bundle.scenario,
                user_tenure_months=bundle.user.tenure_months,
            )

            # Build clean metadata (exclude internal keys)
            clean_meta = {k: v for k, v in bundle.metadata.items() if v is not None}

            records.append(FeedbackRecord(
                id=f"mirage_{self.config.industry}_{seed}_{i:05d}",
                user=bundle.user,
                feedback=final_feedback,
                metadata=clean_meta,
                timestamp=ts,
                scenario=bundle.scenario,
                industry=self.config.industry,
                company_name=self.config.company_name,
                coherence_validation=validation,
            ))

        return records

    def preview(self, count: int = 5, seed: int = 99) -> List[FeedbackRecord]:
        """Generate a small preview batch for inspection."""
        return self.generate(count=count, seed=seed)


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def create_generator(
    industry: str,
    api_key: Optional[str] = None,
    config_path: Optional[str] = None,
) -> MirageGenerator:
    config = load_config(industry, config_path=config_path)
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    llm = GeminiClient(api_key=key)
    return MirageGenerator(config=config, llm_client=llm)


def records_to_dict(records: List[FeedbackRecord]) -> List[Dict[str, Any]]:
    """Serialize records to plain dicts (suitable for JSON output)."""
    return [r.model_dump() for r in records]

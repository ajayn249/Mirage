"""
Mirage LLM Client
Gemini API client with rate limiting, batching, and retry logic.
Generates only feedback text; all metadata is derived deterministically upstream.
"""

import json
import time
import os
import random
from typing import List, Dict, Any, Optional

try:
    from google import genai
    from google.genai import types as genai_types
    GEMINI_AVAILABLE = True
except ImportError:
    try:
        import google.generativeai as genai  # legacy fallback
        genai_types = None
        GEMINI_AVAILABLE = True
    except ImportError:
        GEMINI_AVAILABLE = False

from .models import ContextBundle


# ---------------------------------------------------------------------------
# Communication style → LLM persona descriptors
# ---------------------------------------------------------------------------
_STYLE_PERSONAS = {
    "detailed_technical": (
        "a technically sophisticated power user who writes detailed, precise feedback. "
        "You use technical jargon freely, cite specific features by name, describe "
        "root causes, and often suggest concrete technical solutions."
    ),
    "concise_business": (
        "a busy business professional who writes concise, ROI-focused feedback. "
        "You speak in business terms, mention team impact and workflow efficiency, "
        "and keep sentences short and direct."
    ),
    "casual_consumer": (
        "an everyday casual user who writes natural, conversational feedback. "
        "You use informal language, contractions, and occasionally slang. "
        "You describe your personal experience and feelings."
    ),
    "formal_enterprise": (
        "a senior enterprise decision-maker who writes formal, structured feedback. "
        "You reference contractual obligations, compliance requirements, and escalation paths. "
        "Your tone is measured and professional."
    ),
    "emotional_reactive": (
        "an emotionally expressive user who writes visceral, feeling-driven feedback. "
        "You lead with how you feel, use emphatic language, and make the emotional impact clear."
    ),
}

_SCENARIO_CONTEXT = {
    "angry_enterprise": "You are a senior enterprise client who has experienced a serious, recurring issue causing significant business impact. You are frustrated and escalating.",
    "happy_trial": "You are a trial user who just discovered how valuable this product is. You are genuinely excited and want to share your positive experience.",
    "churning_smb": "You are an SMB owner who is considering canceling your subscription. The product has failed to meet your needs and you are evaluating alternatives.",
    "feature_request": "You are a power user who loves the product but has identified a missing feature that would significantly improve your workflow.",
    "support_crisis": "You have been experiencing a bug for days that others also seem to have. You are frustrated that it hasn't been fixed and you feel unheard.",
    "general_complaint": "You have experienced a frustrating issue and want to provide feedback to help the product improve.",
    "positive_feedback": "You had a great experience and want to share your appreciation and specific things you love about the product.",
}


def build_prompt(bundle: ContextBundle) -> str:
    """
    Build a richly-contextualized prompt for a single feedback record.
    All metadata is pre-determined; we only ask the LLM for feedback text.
    """
    persona = _STYLE_PERSONAS.get(
        bundle.user.communication_style,
        "a regular user"
    )
    scenario_ctx = _SCENARIO_CONTEXT.get(bundle.scenario, "")

    # Sample 4-6 terminology words to encourage usage
    rng = random.Random(bundle.user.persona_seed)
    sample_terms = rng.sample(
        bundle.terminology_pool,
        min(6, len(bundle.terminology_pool))
    )

    taxonomy_leaf = " > ".join(bundle.taxonomy[0].split(" > ")[-2:]) if bundle.taxonomy else bundle.feature_area

    return f"""You are writing a customer feedback submission for {bundle.user.company_name or "a software company"}.

## Your User Persona
You are {persona}
User role: {bundle.user.role}
Account tenure: {bundle.user.tenure_months} months
Segment: {bundle.user.segment}

## Scenario Context
{scenario_ctx}

## Feedback Specifications (MUST match exactly)
- Sentiment: {bundle.sentiment}
- CSAT Score: {bundle.csat_score}/5
- Feature area: {bundle.feature_area.replace("_", " ")}
- Primary taxonomy: {taxonomy_leaf}
- Priority feeling: {bundle.priority}
- Situation summary: {bundle.narrative_hint}

## Industry Context
This is feedback for an industry product. Naturally incorporate some of these relevant terms where appropriate:
{", ".join(sample_terms)}

## Instructions
Write a single piece of customer feedback (2-5 sentences) that:
1. Matches the exact sentiment ({bundle.sentiment}) and CSAT ({bundle.csat_score}/5) — the language MUST feel {bundle.sentiment}
2. Naturally references the feature area "{bundle.feature_area.replace("_", " ")}"
3. Reflects your persona's communication style (see above)
4. Includes 1-3 of the industry-specific terms above where natural
5. Matches the scenario: {bundle.scenario}
6. Feels authentic and specific — NOT generic placeholder text

Output ONLY the feedback text. No preamble, no quotation marks, no labels."""


def build_batch_prompt(bundles: List[ContextBundle]) -> str:
    """
    Build a batch prompt requesting feedback texts for multiple records.
    Returns a prompt that asks for a JSON array of objects.
    """
    specs = []
    for i, bundle in enumerate(bundles):
        persona = _STYLE_PERSONAS.get(bundle.user.communication_style, "a regular user")
        scenario_ctx = _SCENARIO_CONTEXT.get(bundle.scenario, "")
        rng = random.Random(bundle.user.persona_seed)
        sample_terms = rng.sample(bundle.terminology_pool, min(4, len(bundle.terminology_pool)))
        taxonomy_leaf = " > ".join(bundle.taxonomy[0].split(" > ")[-2:]) if bundle.taxonomy else bundle.feature_area

        specs.append({
            "id": i,
            "persona_summary": f"{bundle.user.role}, {bundle.user.tenure_months}mo, {bundle.user.segment}, {bundle.user.communication_style}",
            "scenario": bundle.scenario,
            "scenario_context": scenario_ctx,
            "sentiment": bundle.sentiment,
            "csat": bundle.csat_score,
            "feature_area": bundle.feature_area.replace("_", " "),
            "taxonomy": taxonomy_leaf,
            "priority": bundle.priority,
            "narrative": bundle.narrative_hint,
            "use_terms": sample_terms,
        })

    specs_json = json.dumps(specs, indent=2)

    return f"""Generate {len(bundles)} distinct customer feedback submissions.

For each entry in the JSON below, write authentic feedback that:
- Matches the exact sentiment and CSAT score (language must FEEL that way)
- References the feature area naturally
- Reflects the persona's communication style
- Uses 1-3 of the "use_terms" naturally
- Matches the scenario context
- Is 2-5 sentences, specific (NOT generic)

Entries:
{specs_json}

Return ONLY a JSON array like:
[{{"id": 0, "text": "..."}}, {{"id": 1, "text": "..."}}, ...]

No explanation, no markdown code blocks. Pure JSON array only."""


class GeminiClient:
    """
    Gemini API client with rate limiting and retry logic.
    Falls back to template-based generation if API is unavailable.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
        rpm_limit: int = 15,
        batch_size: int = 8,
        max_retries: int = 3,
    ):
        self.model_name = model
        self.rpm_limit = rpm_limit
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._last_call_times: list[float] = []
        self._model = None
        self._client = None
        self._use_new_sdk = False

        if not GEMINI_AVAILABLE:
            return

        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if key:
            try:
                # New google-genai SDK
                self._client = genai.Client(api_key=key)
                self._model = model  # store model name; use client for calls
                self._use_new_sdk = True
            except AttributeError:
                # Legacy google-generativeai SDK
                genai.configure(api_key=key)
                self._model = genai.GenerativeModel(model)
                self._use_new_sdk = False

    @property
    def available(self) -> bool:
        return self._model is not None and (self._client is not None or not self._use_new_sdk)

    def _rate_limit(self):
        """Enforce RPM limit using a sliding window."""
        now = time.time()
        # Remove timestamps older than 60s
        self._last_call_times = [t for t in self._last_call_times if now - t < 60]
        if len(self._last_call_times) >= self.rpm_limit:
            sleep_for = 60 - (now - self._last_call_times[0]) + 0.5
            if sleep_for > 0:
                time.sleep(sleep_for)
        self._last_call_times.append(time.time())

    def _call(self, prompt: str) -> str:
        """Make a single Gemini API call with retry logic."""
        self._rate_limit()
        for attempt in range(self.max_retries):
            try:
                if getattr(self, "_use_new_sdk", False):
                    response = self._client.models.generate_content(
                        model=self._model, contents=prompt
                    )
                    return response.text.strip()
                else:
                    response = self._model.generate_content(prompt)
                    return response.text.strip()
            except Exception as e:
                err_str = str(e)
                # Quota exhausted — no point retrying, fall back immediately
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    raise RuntimeError(f"QUOTA_EXHAUSTED: {e}")
                if attempt < self.max_retries - 1:
                    backoff = 2 ** attempt + random.uniform(0, 1)
                    time.sleep(backoff)
                else:
                    raise RuntimeError(f"Gemini API call failed after {self.max_retries} attempts: {e}")

    def generate_batch(self, bundles: List[ContextBundle]) -> List[str]:
        """
        Generate feedback texts for a batch of ContextBundles.
        Returns texts in the same order as input bundles.
        """
        if not self.available:
            return [_fallback_text(b) for b in bundles]

        prompt = build_batch_prompt(bundles)
        try:
            raw = self._call(prompt)

            # Strip markdown code fences if present
            raw = raw.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:])
            if raw.endswith("```"):
                raw = "\n".join(raw.split("\n")[:-1])
            raw = raw.strip()

            results = json.loads(raw)
            # Sort by id and extract texts
            by_id = {r["id"]: r["text"] for r in results}
            return [by_id.get(i, _fallback_text(bundles[i])) for i in range(len(bundles))]

        except RuntimeError as e:
            if "QUOTA_EXHAUSTED" in str(e):
                # Rate limited — fall back to templates for this batch
                return [_fallback_text(b) for b in bundles]
            # Other runtime error: try individual calls
            texts = []
            for bundle in bundles:
                try:
                    text = self._call(build_prompt(bundle))
                    texts.append(text)
                except Exception:
                    texts.append(_fallback_text(bundle))
            return texts
        except (json.JSONDecodeError, KeyError, TypeError):
            # Batch parse failed → fall back to individual calls
            texts = []
            for bundle in bundles:
                try:
                    text = self._call(build_prompt(bundle))
                    texts.append(text)
                except Exception:
                    texts.append(_fallback_text(bundle))
            return texts

    def generate_all(
        self,
        bundles: List[ContextBundle],
        progress_callback=None,
    ) -> List[str]:
        """
        Generate feedback texts for all bundles using batch calls.
        Calls progress_callback(done, total) if provided.
        """
        all_texts = []
        total = len(bundles)

        for start in range(0, total, self.batch_size):
            batch = bundles[start: start + self.batch_size]
            texts = self.generate_batch(batch)
            all_texts.extend(texts)
            if progress_callback:
                progress_callback(len(all_texts), total)

        return all_texts


# ---------------------------------------------------------------------------
# Fallback template generator (no API key required)
# Style-aware: templates vary by communication_style to pass user_style_match.
# ---------------------------------------------------------------------------

# (scenario, sentiment) → {style → [templates]}
_FALLBACK_TEMPLATES: dict[tuple, dict[str, list[str]]] = {
    ("angry_enterprise", "negative"): {
        "detailed_technical": [
            "The {feature} regression introduced in {app_v} has caused a complete breakdown of our {term} pipeline. Our engineering team has documented the root cause and filed tickets, but there's been zero resolution. This SLA breach is unacceptable.",
            "After analyzing the latency spike in {feature}, it's clear the {term} integration is broken at the API level. We're losing throughput on every request. This needs to be escalated to your infrastructure team immediately.",
        ],
        "formal_enterprise": [
            "Pursuant to our service agreement, the ongoing {feature} failure constitutes a material breach. The {term} disruption has been documented across our production environment for {tenure} months. We require immediate escalation to your executive team.",
            "We are formally notifying you that the {feature} issue has triggered a compliance review. The {term} malfunction violates our contractual SLA. Our legal team is now involved.",
        ],
        "concise_business": [
            "The {feature} failure is blocking our entire team. {term} is completely broken. This is a critical priority — we need a fix within 24 hours or we're escalating.",
            "KPI impact: {feature} downtime has cost us significant productivity this week. The {term} workflow is unusable. Escalating to your account team now.",
        ],
        "casual_consumer": [
            "I'm so frustrated — {feature} has been broken for literally {tenure} months now! I can't use {term} at all and nobody seems to care. This is completely unacceptable!",
            "Ugh, {feature} is still broken. I've reported this so many times. The {term} thing just doesn't work and I'm honestly thinking about canceling.",
        ],
        "emotional_reactive": [
            "I'm absolutely furious about {feature}. I've been a customer for {tenure} months and this is how I'm treated? The {term} experience is completely ruined and I feel completely ignored.",
            "This is genuinely upsetting. The {feature} has failed me at the worst possible moment. The {term} functionality is destroying my experience and I can't take it anymore.",
        ],
    },
    ("happy_trial", "positive"): {
        "detailed_technical": [
            "Impressive — the {feature} performance is well above what I benchmarked against competitors. The {term} integration is seamless and the API response times are excellent. Definitely upgrading after the trial.",
            "The {feature} architecture is clearly well-designed. The {term} system works exactly as documented and the latency is surprisingly low. This is the kind of engineering quality I was hoping to find.",
        ],
        "formal_enterprise": [
            "After evaluating {feature} during our trial period, we are pleased to report it meets our enterprise requirements. The {term} functionality is robust and well-documented. We intend to recommend this platform to our stakeholders.",
            "The trial evaluation of {feature} has been highly satisfactory. The {term} capabilities align well with our compliance requirements. We are progressing toward a formal procurement review.",
        ],
        "concise_business": [
            "Solid product. {feature} works exactly as advertised, {term} saves real time, and the onboarding was smooth. Converting to paid after the trial.",
            "{feature} is delivering ROI immediately. The {term} workflow cut our process time in half. Highly recommend.",
        ],
        "casual_consumer": [
            "Wow I'm honestly so impressed with {feature}! The {term} thing is really cool and I had no idea this existed. Definitely staying after the trial!",
            "Okay so I've only been trying this for a few days and I'm already obsessed. {feature} is amazing and {term} is exactly what I needed. Love it!",
        ],
        "emotional_reactive": [
            "I'm genuinely thrilled with {feature}! I wasn't expecting to love it this much but the {term} experience is just wonderful. I feel so grateful I decided to try this.",
            "This made my day! {feature} works beautifully and the {term} feature is exactly what I've been missing. I'm so excited to keep exploring everything.",
        ],
    },
    ("churning_smb", "negative"): {
        "detailed_technical": [
            "After monitoring {feature} performance for {tenure} months, the degradation is undeniable. The {term} integration has an error rate that's completely unacceptable for production use. We're migrating to an alternative.",
            "The technical debt in {feature} is now blocking our {term} workflow. We've profiled the issue thoroughly and there's no upstream fix in sight. Canceling our subscription next month.",
        ],
        "concise_business": [
            "Can't justify the cost with {feature} in this state. {term} doesn't meet our workflow needs. Evaluating alternatives — expecting to churn next month.",
            "ROI is negative. {feature} downtime has hurt our KPIs. The {term} capability we were promised isn't there. We're switching.",
        ],
        "casual_consumer": [
            "Honestly I've been trying to make {feature} work for like {tenure} months and I just can't. {term} is too confusing and too unreliable. Probably gonna cancel.",
            "I really wanted to love this but {feature} keeps letting me down. I just don't think {term} works the way it should. Looking at other options now.",
        ],
        "formal_enterprise": [
            "Following our {tenure}-month evaluation, {feature} has not met the performance benchmarks specified in our contract. The {term} deficiencies are material. We are initiating the cancellation process.",
            "We are formally notifying you of our intent to terminate our subscription. The {feature} limitations and persistent {term} issues have made this platform untenable for our operations.",
        ],
        "emotional_reactive": [
            "I'm so disappointed. I really believed in this platform and {feature} has just let me down over and over. The {term} experience feels broken and I feel unheard. Time to move on.",
            "Honestly heartbroken about this. I loved {feature} when it worked but the {term} problems have made it unusable. I'm canceling and I'm genuinely sad about it.",
        ],
    },
    ("feature_request", "neutral"): {
        "detailed_technical": [
            "Feature request: the {feature} module needs {term} support. Currently there's no API endpoint for this and we're having to build workarounds. A native integration would significantly improve our pipeline throughput.",
            "Would love to see {term} configuration exposed in the {feature} settings. Right now we're using a manual workaround but it introduces latency. A proper implementation would be much cleaner.",
        ],
        "concise_business": [
            "Feature request: add {term} to the {feature} workflow. This would improve team productivity and is something our stakeholders have been asking for.",
            "Would be great to have {term} support in {feature}. It's a gap that's affecting our adoption metrics. Happy to share our use case.",
        ],
        "casual_consumer": [
            "Hey, would it be possible to add {term} to {feature}? I think it would be really useful and I know a lot of people who'd love it. Just a thought!",
            "I keep wishing {feature} had {term}. It would make things so much easier for me. Is that something you're considering? Would really appreciate it!",
        ],
        "formal_enterprise": [
            "We formally request the addition of {term} capabilities to the {feature} module. This enhancement would enable compliance with our internal governance standards and is a prerequisite for enterprise-wide deployment.",
            "On behalf of our organization, we are submitting a feature request for {term} integration within {feature}. This capability is essential for our regulatory reporting requirements.",
        ],
        "emotional_reactive": [
            "I would absolutely love it if you added {term} to {feature}! It would genuinely make my experience so much better and I'd use the product so much more. Please consider it!",
            "I keep thinking about how amazing {feature} would be with {term} support. It would make me feel so much more connected to the platform. Would mean the world to me!",
        ],
    },
    ("support_crisis", "negative"): {
        "detailed_technical": [
            "The {feature} bug introduced in the latest build is causing widespread {term} failures. I've traced it to a regression in the sync layer. Multiple users are reporting the same stack trace. This needs an urgent hotfix.",
            "Still experiencing the {feature} outage. The {term} endpoint is returning 500 errors consistently. I've checked the community and hundreds of users are affected. Where's the incident postmortem?",
        ],
        "concise_business": [
            "{feature} is down again. Same {term} issue as last week. Team is blocked. Need a resolution ETA immediately — this is impacting our metrics.",
            "Third time this month {feature} has failed. The {term} workflow is completely broken. Multiple colleagues are reporting the same issue. This needs to be fixed urgently.",
        ],
        "casual_consumer": [
            "Why is {feature} broken AGAIN?! I just want to use {term} normally. Everyone in the forums has the same problem. This is so frustrating!",
            "Still broken. {feature} not working, can't access {term}, submitted a ticket days ago and nothing. I'm not the only one experiencing this!",
        ],
        "formal_enterprise": [
            "The ongoing {feature} service disruption constitutes a breach of our SLA. The {term} malfunction is affecting multiple enterprise clients. We require an immediate incident report and resolution timeline.",
            "We have documented the {feature} failure pattern across our organization. The {term} system has been unavailable for an unacceptable period. This requires executive escalation.",
        ],
        "emotional_reactive": [
            "I'm so upset — {feature} is broken AGAIN and I can't use {term} at all! I know other people are having the same issue. This is making me so stressed. Please fix this!",
            "Completely devastated that {feature} is still broken. The {term} problem is ruining everything. Why isn't anyone fixing this? So many people are affected!",
        ],
    },
    ("general_complaint", "negative"): {
        "detailed_technical": [
            "The {feature} module has a clear regression — {term} latency has increased by roughly 3x since the last update. Profiling shows the bottleneck is in the data layer. This needs to be addressed.",
            "There's a bug in {feature} that's causing {term} to fail on specific input configurations. I've reproduced it consistently and can provide a detailed bug report if needed.",
        ],
        "concise_business": [
            "{feature} is not meeting expectations. The {term} workflow has broken our process and is costing the team time. This needs to be fixed.",
            "Reporting an issue with {feature}. {term} is unreliable and it's affecting our team's productivity. Please prioritize.",
        ],
        "casual_consumer": [
            "Ugh, {feature} is just not working right. Every time I try to use {term} something goes wrong. Really frustrating honestly.",
            "I really like this app but {feature} keeps giving me trouble. The {term} part specifically just doesn't work the way it should. Please fix it!",
        ],
        "formal_enterprise": [
            "We wish to formally report a deficiency in {feature}. The {term} functionality is not performing to documented specifications and is impacting our operations.",
            "The {feature} issue has been documented and reproduced across our environment. The {term} behavior deviates from expected standards. We request a formal response.",
        ],
        "emotional_reactive": [
            "I'm so frustrated with {feature}! The {term} problem keeps happening and I'm at my wit's end. Why can't this just work properly?",
            "Honestly really upset about {feature}. I rely on {term} daily and when it breaks it really affects me. Please take this seriously.",
        ],
    },
    ("positive_feedback", "positive"): {
        "detailed_technical": [
            "The {feature} implementation is excellent — {term} performance is well-optimized and the API is clean and well-documented. Impressed with the engineering quality.",
            "Really appreciate how the {feature} system handles {term} — the throughput is impressive and the latency is consistently low. Great technical execution.",
        ],
        "concise_business": [
            "{feature} is working great. {term} saves us real time and the team adoption has been smooth. Excellent product.",
            "Positive update: {feature} has delivered measurable ROI. The {term} workflow is intuitive and our team loves it.",
        ],
        "casual_consumer": [
            "Omg I love {feature} so much!! The {term} feature is literally amazing and makes everything so much easier. Keep it up!",
            "Just wanted to say I really love {feature}. The {term} experience is super smooth and I recommend it to everyone. Great job!",
        ],
        "formal_enterprise": [
            "We are pleased to formally commend the {feature} performance. The {term} capabilities have exceeded our enterprise requirements and we are highly satisfied with the platform.",
            "Following our deployment of {feature}, we wish to acknowledge the excellent {term} functionality. It has met all contractual requirements and we are progressing toward expansion.",
        ],
        "emotional_reactive": [
            "I'm absolutely thrilled with {feature}! The {term} experience is just wonderful and makes me so happy every time I use it. Thank you so much!",
            "Honestly, {feature} made my day. The {term} works so beautifully and I feel so good about this product. I'm genuinely grateful!",
        ],
    },
}

_GENERIC_TEMPLATES: dict[str, list[str]] = {
    "detailed_technical": [
        "The {feature} module requires attention — the {term} configuration isn't behaving as expected based on the documentation. Happy to provide a detailed bug report.",
    ],
    "concise_business": [
        "Feedback on {feature}: the {term} functionality needs improvement. Happy to elaborate on our use case.",
    ],
    "casual_consumer": [
        "Just wanted to mention that {feature} could be better. The {term} thing specifically isn't quite right for me.",
    ],
    "formal_enterprise": [
        "We are submitting formal feedback regarding {feature}. The {term} functionality warrants further attention.",
    ],
    "emotional_reactive": [
        "I just feel like {feature} could be so much better. The {term} experience really affects how I feel about the product.",
    ],
}


def _fallback_text(bundle: ContextBundle) -> str:
    """Generate a style-aware template fallback text without API calls."""
    rng = random.Random(bundle.user.persona_seed)
    key = (bundle.scenario, bundle.sentiment)
    style = bundle.user.communication_style

    style_templates = (
        (_FALLBACK_TEMPLATES.get(key) or {}).get(style)
        or (_FALLBACK_TEMPLATES.get((bundle.scenario, "negative")) or {}).get(style)
        or _GENERIC_TEMPLATES.get(style)
        or ["The {feature} experience has been notable. The {term} functionality is something I wanted to highlight."]
    )

    template = rng.choice(style_templates)
    term = rng.choice(bundle.terminology_pool) if bundle.terminology_pool else "feature"
    feature = bundle.feature_area.replace("_", " ")
    tenure = bundle.user.tenure_months
    app_v = bundle.metadata.get("app_version", "latest")

    return template.format(feature=feature, term=term, tenure=tenure, app_v=app_v)

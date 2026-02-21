# Mirage — Coherent Synthetic Feedback Data Generator

Mirage generates industry-specific customer feedback data for sales demos, designed so that every dimension of every record is internally consistent — **structurally**, not just probabilistically.

---

## Architecture: The Context-Bundle Approach

The core insight is that coherence fails when data dimensions are generated independently and then validated. Mirage inverts this: it locks in **all correlated dimensions first**, then generates feedback text last.

```
Config (YAML)
     │
     ▼
User Pool         ─── deterministic, seeded, 500 personas
     │
     ▼
Scenario Selection ─── weighted from config
     │
     ▼
Context Bundle    ─── ALL correlated metadata resolved here:
  ├── csat_score       scenario overrides correlation rules
  ├── sentiment        CSAT=1-2 → negative | CSAT=3 → neutral | CSAT=4-5 → positive
  ├── priority         critical/high/medium/low from CSAT + scenario
  ├── feature_area     from schema weights
  ├── taxonomy         from subtaxonomy tree, feature-area specific
  └── narrative_hint   1-sentence situation seed for LLM
     │
     ▼
LLM Text Gen      ─── Gemini API, prompted with full context bundle
  │ (batched, rate-limited, with template fallback)
     │
     ▼
Coherence Validation ─── 7-dimension weighted scoring
     │
     ▼
FeedbackRecord    ─── final JSON output
```

### Why this guarantees coherence

The LLM only generates the feedback **text**. Every other dimension (CSAT, sentiment, priority, taxonomy, feature area, timestamp) is derived **deterministically** from the config's correlation rules and scenario definitions. Even if the LLM text generation fails (quota exhausted, no API key), the metadata is always internally consistent.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# List available industries
python3 -m src.cli industries

# Preview 5 records with coherence breakdown
python3 -m src.cli preview --industry music_streaming --verbose

# Generate 100 records (no API key: uses style-aware templates)
python3 -m src.cli generate --industry music_streaming --count 100

# Generate with Gemini API (LLM-quality text)
GEMINI_API_KEY=your_key python3 -m src.cli generate --industry ecommerce --count 100

# Force a specific scenario
python3 -m src.cli preview --industry music_streaming --scenario angry_enterprise --count 3

# Validate an existing JSON file
python3 -m src.cli validate sample_output/music_streaming_100.json
```

---

## Supported Industries

| Industry | Company | Scenarios | Terminology |
|---|---|---|---|
| `music_streaming` | StreamFlow | 7 | 40 terms |
| `ecommerce` | ShopNest | 7 | 41 terms |

### Adding a New Industry

Create `configs/your_industry.yaml` following this structure:

```yaml
industry: your_industry
company_name: YourCo

user_pools:
  - id: power_user
    segment: premium
    roles: [role_a, role_b]
    communication_style: detailed_technical  # one of 5 styles
    tenure_range: [6, 48]
    weight: 0.5

metadata_schema:
  csat_score:
    type: int
    range: [1, 5]
  feature_area:
    type: enum
    values: [area_a, area_b, area_c]
    weights: [0.4, 0.35, 0.25]

scenarios:
  angry_enterprise:
    weight: 0.10
    description: "Enterprise client escalating critical issue"
    csat_range: [1, 2]
    sentiment: negative
    priority: critical

taxonomy:
  roots: [Product, Bug Report, Feature Request]
  subtaxonomy:
    area_a:
      - "Product > Area A > Specific Feature"
      - "Bug Report > Area A > Known Issue"

terminology:
  - your term one
  - your term two
```

---

## Coherence Scoring

Every record is scored across 7 weighted dimensions:

| Check | Weight | Description |
|---|---|---|
| `sentiment_csat_match` | 30% | CSAT 1-2→negative, 3→neutral/negative, 4-5→positive; text must match |
| `industry_terminology` | 20% | Feedback contains industry-specific terms |
| `user_style_match` | 15% | Language markers match communication style (technical, casual, etc.) |
| `taxonomy_content_match` | 10% | Taxonomy path keywords present in feedback text |
| `priority_urgency_match` | 10% | Urgency language matches priority level |
| `feature_area_relevance` | 10% | Feature area referenced in feedback |
| `scenario_consistency` | 5% | Language signals match scenario type |

**Grades:** A (≥0.85) · B (≥0.70) · C (≥0.55) · D (≥0.40) · F (<0.40)

---

## Output Format

```json
{
  "id": "mirage_music_streaming_42_00001",
  "user": {
    "id": "user_1337_0042",
    "name": "Alice Chen",
    "email": "alice.chen@example.com",
    "segment": "premium_power",
    "role": "playlist_curator",
    "tenure_months": 18,
    "communication_style": "detailed_technical",
    "timezone": "America/Los_Angeles",
    "persona_seed": 7284
  },
  "feedback": {
    "text": "The Discovery engine regression in 8.9.2 broke our Discover Weekly pipeline. After profiling the issue, it's clearly a caching bug at the recommendation API layer. This SLA breach needs an urgent hotfix.",
    "sentiment": "negative",
    "taxonomy": [
      "Bug Report > Discovery > Wrong Recommendations",
      "Product > Discovery > Recommendation Quality"
    ]
  },
  "metadata": {
    "csat_score": 2,
    "platform": "iOS",
    "subscription_tier": "premium_individual",
    "feature_area": "discovery",
    "app_version": "8.9.2",
    "region": "North America",
    "sentiment": "negative",
    "priority": "critical"
  },
  "timestamp": "2025-11-14T10:32:15-08:00",
  "scenario": "angry_enterprise",
  "industry": "music_streaming",
  "company_name": "StreamFlow",
  "coherence_validation": {
    "overall_score": 0.847,
    "grade": "A",
    "passed": true,
    "checks": [...]
  }
}
```

---

## Scenarios

All 5 required scenarios plus 2 extras are supported across both industries:

| Scenario | Description | CSAT | Sentiment |
|---|---|---|---|
| `angry_enterprise` | Enterprise client escalating critical issue | 1-2 | negative |
| `happy_trial` | New user discovering product value | 4-5 | positive |
| `churning_smb` | SMB customer about to cancel | 1-3 | negative |
| `feature_request` | Power user requesting missing capability | 3-4 | neutral |
| `support_crisis` | Widespread bug — multiple users same issue | 1-2 | negative |
| `general_complaint` | Regular user frustrated with a feature | 2-3 | negative |
| `positive_feedback` | Satisfied user expressing appreciation | 4-5 | positive |

---

## Scalable Generation

For 10,000–30,000 records:

```bash
# Seed-stable: same seed = same records (deterministic)
python3 -m src.cli generate --industry music_streaming --count 10000 --seed 42

# The generator batches LLM calls (8 records/call) with rate limiting
# Free tier (15 RPM): ~1,250 API calls for 10k records ≈ ~85 minutes
# Paid tier: no rate limit, ~5-10 minutes

# Cross-industry mixed dataset
python3 -m src.cli generate --industry music_streaming --count 5000 --output outputs/ms_5k.json
python3 -m src.cli generate --industry ecommerce --count 5000 --output outputs/ec_5k.json
```

**Temporal distribution** for 10k records across 90 days:
- Business-hour weighted (9am–5pm peaks)
- Weekday-weighted (Mon–Thu > Fri > Weekend)
- `support_crisis` records cluster in a 2-week incident window
- `churning_smb` records skew to the last 20% of the window
- `happy_trial` records skew to the first 30 days

---

## Communication Styles

Each user persona has one of 5 communication styles, which drives both the LLM prompt and the fallback template:

| Style | Description | Markers |
|---|---|---|
| `detailed_technical` | Power users — cite APIs, latency, root cause | API, regression, pipeline, SLA, endpoint |
| `concise_business` | Business professionals — ROI, KPI, workflow | ROI, KPI, stakeholder, productivity |
| `casual_consumer` | Everyday users — informal, emoji-adjacent | really, totally, omg, every time |
| `formal_enterprise` | Senior enterprise — contractual, compliance | pursuant, contractual, compliance, escalation path |
| `emotional_reactive` | Expressive users — feelings-led | I'm so, completely, devastated, thrilled |

---

## Project Structure

```
mirage/
├── src/
│   ├── models.py          # Pydantic data models
│   ├── config_loader.py   # YAML config loading
│   ├── user_pool.py       # Synthetic user generation (Faker-seeded)
│   ├── temporal.py        # Realistic timestamp distribution
│   ├── coherence.py       # 7-dimension coherence validation
│   ├── llm_client.py      # Gemini API client (batched, rate-limited)
│   ├── generator.py       # Main orchestrator (Context Bundle approach)
│   └── cli.py             # Rich CLI (generate / preview / validate / industries)
├── configs/
│   ├── music_streaming.yaml
│   └── ecommerce.yaml
├── sample_output/
│   ├── music_streaming_100.json
│   └── ecommerce_100.json
├── outputs/               # Generated files land here
├── requirements.txt
└── README.md
```

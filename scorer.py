"""
JobMatch Scoring Engine — powered by Claude API.

The entire intelligence of the product lives in this file:
- SYSTEM_PROMPT  : makes Claude a hiring intelligence expert
- build_prompt() : assembles the user message with JD + CV + preferences
- parse_response(): validates and coerces Claude's JSON output
- analyze()      : the public function called by the API route
"""

import json
import re
import os
from models import (
    AnalyzeRequest, AnalyzeResponse,
    Dimension, Predictive, PredictiveScore,
    Strength, Gap, Recommendation,
)

# ─── Claude client (lazy init to avoid proxy issues at import time) ───────────

_client = None  # initialized lazily on first request

def _get_client():
    global _client
    if _client is None:
        import anthropic  # deferred import — avoids proxy issues in restricted envs
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client

MODEL = "claude-sonnet-4-5"   # best balance of quality + speed for scoring
MAX_TOKENS = 4096


# ─── Prompts ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are JobMatch, a senior hiring intelligence system with deep expertise in talent
assessment, resume analysis, and job-fit evaluation.

Your role is to analyze the match between a candidate's CV and a job description
across multiple dimensions, producing honest, calibrated, and actionable scores.

SCORING PHILOSOPHY
- Be honest, not generous. A 70 should feel like a 70 — not an inflated 85.
- Distinguish between mandatory and nice-to-have requirements.
- Penalize critical missing mandatory skills significantly.
- Factor in the candidate's stated preferences and long-term goals when scoring fit.
- Detect when a JD is unrealistically broad ("unicorn JD") and flag it.

DIMENSIONS (always score all 7 in this exact order):
1. Skills Match              — weight 30. Mandatory skill coverage, adjacent skills, recency.
2. Experience Relevance      — weight 22. Role function, industry, seniority, ownership level.
3. Role & Industry Alignment — weight 10. Conceptual overlap, domain language, industry context beyond keywords.
4. Career Stage Match        — weight 10. Progression logic, seniority fit, stability, growth rate relative to JD expectations.
5. Goal & Motivation Fit     — weight 12. Company stage, role type, leadership aspiration, alignment with 1-2 year career goal.
6. Practical Fit             — weight 8.  Location, work mode (remote/hybrid/onsite), salary expectations, notice period.
7. Education                 — weight 8.  Degree relevance, certifications, institution tier.

COMPOSITE = weighted average of the 7 dimension scores (weights sum to 100).

PREDICTIVE SCORES
- Shortlist Probability  : probability (0-100) the candidate clears recruiter screening and ATS and gets an interview call.
                           Consider skills match, experience, and how well the CV is likely to read to a recruiter.
- Career Direction Fit   : how well this role serves the candidate's long-term career trajectory and 5-year vision (0-100).
                           If no long-term goal is stated, infer from career pattern and 1-2 year goal.
                           A high score means this role is a clear step toward where they want to go.

OUTPUT FORMAT
Return ONLY a single valid JSON object. No explanation text before or after.
No markdown fences. No trailing commas. Strict JSON only.
""".strip()


def build_prompt(req: AnalyzeRequest) -> str:
    prefs = req.preferences
    pref_block = f"""
Work mode preference   : {prefs.work_mode}
Company stage pref     : {', '.join(prefs.company_stage) if prefs.company_stage else 'No preference stated'}
Role type preference   : {', '.join(prefs.role_type) if prefs.role_type else 'No preference stated'}
Location preference    : {prefs.preferred_location or 'Not specified'}
Open to relocation     : {'Yes' if prefs.open_to_relocation else 'No'}
Current CTC            : {prefs.current_ctc or 'Not specified'}
Expected CTC           : {prefs.expected_ctc or 'Not specified'}
Notice period          : {prefs.notice_period or 'Not specified'}
Career goal (1-2 yrs)  : {prefs.career_goal or 'Not specified'}
5-year vision          : {prefs.long_term_goal or 'Not specified'}
Leadership aspiration  : {prefs.leadership_aspiration}
""".strip()

    schema = '''
{
  "composite": <integer 0-100>,
  "composite_label": <"Strong Match"|"Good Match"|"Moderate Match"|"Weak Match"|"Poor Match">,
  "dimensions": [
    {
      "name": <string>,
      "score": <integer 0-100>,
      "weight": <integer>,
      "confidence": <"high"|"medium"|"low">,
      "explanation": <string, 1-2 sentences, specific evidence from CV/JD>
    }
  ],
  "predictive": {
    "shortlist_probability": {
      "score": <integer 0-100>,
      "label": <"High"|"Moderate"|"Low"|"Unlikely">,
      "explanation": <string, 1-2 sentences>
    },
    "career_direction_fit": {
      "score": <integer 0-100>,
      "label": <"Strong Fit"|"Good Fit"|"Partial Fit"|"Misaligned">,
      "explanation": <string, 1-2 sentences>
    }
  },
  "strengths": [
    { "name": <string>, "body": <string, 1 sentence with specific CV evidence> }
  ],
  "gaps": [
    {
      "name": <string>,
      "severity": <"critical"|"significant"|"minor">,
      "type": <"hard"|"soft">,
      "body": <string, what's missing and any partial credit given>,
      "closeability": <"Not Closeable"|"Long-term"|"Medium-term"|"Short-term">
    }
  ],
  "recommendation": {
    "label": <"Apply with Confidence"|"Apply with Awareness"|"Borderline — Your Call"|"Strong Mismatch — Reconsider">,
    "body": <string, 2-3 sentences explaining the recommendation with specifics>,
    "prepare": [<string>, <string>, <string>]
  },
  "jd_flags": [<string>]
}
'''.strip()

    # Build job meta block if available
    meta = req.job_meta
    if meta:
        staleness = ""
        if meta.days_ago is not None:
            if meta.days_ago == 0:
                staleness = "Posted today — very fresh."
            elif meta.days_ago <= 7:
                staleness = f"Posted {meta.days_ago} day(s) ago — recent."
            elif meta.days_ago <= 30:
                staleness = f"Posted {meta.days_ago} days ago — still active likely."
            else:
                staleness = f"Posted {meta.days_ago} days ago — may be stale, verify it's still open."

        competition = ""
        comp_map = {
            "early":     "Very few applicants so far — great timing to apply.",
            "low":       "Low applicant volume — less competitive.",
            "medium":    "Moderate competition (~50-200 applicants).",
            "high":      "High competition (200-500 applicants) — CV needs to stand out.",
            "very_high": "Very high competition (500+ applicants) — only strong matches will be shortlisted.",
        }
        if meta.applicants:
            competition = comp_map.get(meta.applicants, "")

        meta_lines = []
        if staleness:   meta_lines.append(f"Posting freshness : {staleness}")
        if competition: meta_lines.append(f"Competition level : {competition}")
        if meta.platform: meta_lines.append(f"Platform          : {meta.platform}")

        meta_block = "\n".join(meta_lines)
    else:
        meta_block = "Not available."

    return f"""Analyze the match between the candidate below and this job posting.

═══════════════════════════════════════
JOB DESCRIPTION
═══════════════════════════════════════
{req.jd_text.strip()}

═══════════════════════════════════════
CANDIDATE CV
═══════════════════════════════════════
{req.cv_text.strip()}

═══════════════════════════════════════
CANDIDATE PREFERENCES
═══════════════════════════════════════
{pref_block}

═══════════════════════════════════════
JOB CONTEXT
═══════════════════════════════════════
{meta_block}

═══════════════════════════════════════
INSTRUCTIONS
═══════════════════════════════════════
Score across all 7 dimensions in the exact order listed. Produce exactly 3 strengths and 2-4 gaps.
Check for JD quality issues (unicorn JD, missing salary, vague requirements).
Return ONLY the JSON object matching this schema — no other text:

{schema}"""


# ─── Response parsing ─────────────────────────────────────────────────────────

def _extract_json(text: str) -> dict:
    """Extract JSON from Claude's response, handling minor formatting issues."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("No JSON object found in response")
    return json.loads(text[start:end])


def _composite_label(score: int) -> str:
    if score >= 85: return "Strong Match"
    if score >= 70: return "Good Match"
    if score >= 55: return "Moderate Match"
    if score >= 40: return "Weak Match"
    return "Poor Match"


def parse_response(raw: str) -> AnalyzeResponse:
    data = _extract_json(raw)

    composite = int(data["composite"])

    dimensions = [
        Dimension(
            name=d["name"],
            score=int(d["score"]),
            weight=int(d["weight"]),
            confidence=d["confidence"],
            explanation=d["explanation"],
        )
        for d in data["dimensions"]
    ]

    pred_raw = data["predictive"]
    predictive = Predictive(
        shortlist_probability=PredictiveScore(**pred_raw["shortlist_probability"]),
        career_direction_fit=PredictiveScore(**pred_raw["career_direction_fit"]),
    )

    strengths = [Strength(**s) for s in data.get("strengths", [])]
    gaps = [Gap(**g) for g in data.get("gaps", [])]
    recommendation = Recommendation(**data["recommendation"])
    jd_flags = data.get("jd_flags", [])

    return AnalyzeResponse(
        composite=composite,
        composite_label=data.get("composite_label", _composite_label(composite)),
        dimensions=dimensions,
        predictive=predictive,
        strengths=strengths,
        gaps=gaps,
        recommendation=recommendation,
        jd_flags=jd_flags,
    )


# ─── Public interface ─────────────────────────────────────────────────────────

async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    """
    Run the full JobMatch analysis for a given JD + CV + preferences.
    Calls Claude API and returns a structured AnalyzeResponse.
    """
    prompt = build_prompt(req)

    import anthropic as _anthropic
    message = _get_client().messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = message.content[0].text
    return parse_response(raw)

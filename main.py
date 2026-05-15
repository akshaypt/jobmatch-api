"""
JobMatch API — FastAPI application entry point.

Endpoints:
  GET  /          → health check
  POST /analyze   → full JD + CV match analysis
"""

import time
import os
from dotenv import load_dotenv
load_dotenv()  # loads .env in local dev; Railway injects env vars directly

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from models import AnalyzeRequest, AnalyzeResponse
from scorer import analyze


# ─── App setup ────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Validate env on startup — fail fast rather than on first request
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
    yield


app = FastAPI(
    title="JobMatch API",
    description="Candidate-side job match scoring engine powered by Claude.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — allow the Chrome extension and any local dev origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # tighten to extension origin in production
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def health():
    return {"status": "ok", "service": "JobMatch API", "version": "0.1.0"}


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Scoring"])
async def analyze_job(req: AnalyzeRequest):
    """
    Analyze the match between a candidate (CV + preferences) and a job description.

    Returns composite score, 8 dimension scores, 3 predictive scores,
    gap analysis, strengths, and an application recommendation.
    """
    t0 = time.perf_counter()

    try:
        result = await analyze(req)
    except ValueError as e:
        # JSON parsing failure — Claude returned malformed output
        raise HTTPException(
            status_code=502,
            detail=f"Scoring engine returned unparseable output: {e}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {e}",
        )

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[analyze] composite={result.composite} elapsed={elapsed}s")
    return result

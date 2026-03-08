"""
Resume Score Checker — Flask REST API
======================================
Uses HuggingFace Transformers pipeline with Llama model
for resume vs job description scoring.

Pipeline Architecture:
    scorer = pipeline("text-classification", model="meta-llama/Llama-3-8b-instruct")
    result = scorer(resume_text + "[SEP]" + jd_text)

Endpoints:
    POST /api/score      → full resume analysis
    GET  /api/health     → health check
    GET  /api/model-info → model metadata
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from pipeline import ResumeScoringPipeline
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Allow Streamlit frontend to call this API

# ── Initialize pipeline once at startup (expensive operation)
logger.info("Loading Llama pipeline...")
pipeline = ResumeScoringPipeline()
logger.info("Pipeline ready ✓")


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "ok",
        "model": pipeline.model_name,
        "pipeline_type": pipeline.task,
        "device": pipeline.device
    })


@app.route("/api/model-info", methods=["GET"])
def model_info():
    """Returns model metadata"""
    return jsonify({
        "model_name": pipeline.model_name,
        "task": pipeline.task,
        "labels": pipeline.labels,
        "max_tokens": pipeline.max_tokens,
        "framework": "HuggingFace Transformers + PyTorch"
    })


@app.route("/api/score", methods=["POST"])
def score_resume():
    """
    Main scoring endpoint.

    Request Body (JSON):
        {
            "resume": "Full resume text...",
            "job_description": "Job description text..."
        }

    Response:
        {
            "overall_score": 82,
            "grade": "A",
            "pipeline_label": "STRONG_MATCH",
            "pipeline_confidence": 0.9134,
            "ats_score": 85,
            "keyword_score": 78,
            "experience_score": 80,
            "skills_score": 88,
            "matched_keywords": [...],
            "missing_keywords": [...],
            "strengths": [...],
            "improvements": [...],
            "hr_verdict": "...",
            "processing_time_ms": 1240
        }
    """
    start = time.time()

    # ── Validate input
    data = request.get_json()
    if not data:
        return jsonify({"error": "Request body must be JSON"}), 400

    resume_text = data.get("resume", "").strip()
    jd_text     = data.get("job_description", "").strip()

    if not resume_text:
        return jsonify({"error": "Field 'resume' is required and cannot be empty"}), 422
    if not jd_text:
        return jsonify({"error": "Field 'job_description' is required and cannot be empty"}), 422
    if len(resume_text) < 100:
        return jsonify({"error": "Resume text is too short (minimum 100 characters)"}), 422
    if len(jd_text) < 50:
        return jsonify({"error": "Job description is too short (minimum 50 characters)"}), 422

    # ── Run pipeline
    logger.info("Running scoring pipeline...")
    try:
        result = pipeline.run(resume_text, jd_text)
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        return jsonify({"error": f"Pipeline failed: {str(e)}"}), 500

    # ── Add metadata
    result["processing_time_ms"] = round((time.time() - start) * 1000)
    result["model_used"] = pipeline.model_name

    logger.info(f"Score: {result.get('overall_score')} | Label: {result.get('pipeline_label')} | {result['processing_time_ms']}ms")
    return jsonify(result), 200


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found", "available": ["/api/health", "/api/score", "/api/model-info"]}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed"}), 405


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

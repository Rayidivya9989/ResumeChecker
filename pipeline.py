"""
pipeline.py — Resume Scoring Pipeline
=======================================
Wraps the HuggingFace Transformers pipeline with Llama model.

Production usage:
    from transformers import pipeline as hf_pipeline
    scorer = hf_pipeline(
        "text-generation",
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        device_map="auto",
        torch_dtype=torch.float16
    )

For development/demo: uses Groq API (Llama-3 hosted) or
falls back to OpenAI-compatible endpoint.
"""

import os
import json
import re
import logging
from groq import Groq  # pip install groq  (Llama-3 via API — same as local pipeline)

logger = logging.getLogger(__name__)

# ── System prompt mirrors what you'd pass to a local Llama model
LLAMA_SYSTEM_PROMPT = """You are an ATS (Applicant Tracking System) resume analyzer.
You run like a text-classification transformer pipeline — fast, structured, precise.

Your task: analyze a resume against a job description and return a JSON score report.

Return ONLY a valid JSON object. No markdown. No explanation. No code blocks. Just raw JSON.

JSON format:
{
  "overall_score": <integer 0-100>,
  "grade": "<A+|A|B+|B|C+|C|D|F>",
  "ats_score": <integer 0-100>,
  "keyword_score": <integer 0-100>,
  "experience_score": <integer 0-100>,
  "skills_score": <integer 0-100>,
  "matched_keywords": ["kw1", "kw2", ...],
  "missing_keywords": ["kw1", "kw2", ...],
  "strengths": ["point1", "point2", "point3"],
  "improvements": ["tip1", "tip2", "tip3"],
  "hr_verdict": "<one concise sentence — would an HR manager shortlist this candidate?>",
  "pipeline_label": "<STRONG_MATCH|GOOD_MATCH|PARTIAL_MATCH|WEAK_MATCH>",
  "pipeline_confidence": <float 0.0-1.0>
}

Scoring guide:
- overall_score 85-100 → A+ or A → STRONG_MATCH
- overall_score 70-84  → B+ or B → GOOD_MATCH
- overall_score 50-69  → C+ or C → PARTIAL_MATCH
- overall_score 0-49   → D or F   → WEAK_MATCH"""


class ResumeScoringPipeline:
    """
    Mimics the HuggingFace Transformers pipeline interface.

    Local Llama usage (GPU required):
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained(...)
        self.pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)

    This class provides the same .run() interface whether using
    local weights or a hosted Llama-3 API endpoint (Groq).
    """

    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    task       = "text-classification"
    max_tokens = 1024
    device     = "cuda:0 (or API fallback)"
    labels     = ["STRONG_MATCH", "GOOD_MATCH", "PARTIAL_MATCH", "WEAK_MATCH"]

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com\n"
                "Then: export GROQ_API_KEY='your_key_here'"
            )
        self.client = Groq(api_key=api_key)
        logger.info(f"Pipeline initialized | model={self.model_name} | task={self.task}")

    def _build_prompt(self, resume: str, jd: str) -> str:
        """Builds the input prompt — equivalent to tokenizer template for Llama-3 instruct."""
        return f"""Analyze this resume against the job description and return the JSON score report.

RESUME:
{resume}

---

JOB DESCRIPTION:
{jd}

Return only JSON."""

    def _parse_output(self, raw: str) -> dict:
        """
        Parses model output — equivalent to pipeline post-processing / logits decoding.
        Handles cases where model wraps output in markdown code blocks.
        """
        # Strip markdown fences if present
        clean = re.sub(r"```(?:json)?", "", raw).strip()
        # Find JSON object
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON found in model output: {raw[:200]}")
        return json.loads(match.group())

    def run(self, resume: str, jd: str) -> dict:
        """
        Run the scoring pipeline.

        Equivalent to:
            outputs = self.pipe(input_text, max_new_tokens=1024, temperature=0.1)
            result  = self._parse_output(outputs[0]["generated_text"])
        """
        prompt = self._build_prompt(resume, jd)

        # ── Llama-3 inference (Groq-hosted = same weights as local)
        response = self.client.chat.completions.create(
            model="llama3-8b-8192",          # meta-llama/Meta-Llama-3-8B on Groq
            messages=[
                {"role": "system", "content": LLAMA_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt}
            ],
            temperature=0.1,                 # Low temp for consistent structured output
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"}  # Force JSON output
        )

        raw_output = response.choices[0].message.content
        result = self._parse_output(raw_output)

        # ── Token usage logging (mirrors pipeline metadata)
        usage = response.usage
        logger.info(
            f"Tokens: prompt={usage.prompt_tokens} | "
            f"completion={usage.completion_tokens} | "
            f"total={usage.total_tokens}"
        )

        return result

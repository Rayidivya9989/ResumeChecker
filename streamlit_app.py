"""
Resume Score Checker — Streamlit Frontend
==========================================
Connects to Flask API (localhost:5000) which runs
the Llama-3 transformer pipeline for scoring.

Run:
    streamlit run streamlit_app.py
"""

import streamlit as st
import requests
import time
import json

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:5000/api"

st.set_page_config(
    page_title="Resume Score Checker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark terminal aesthetic */
    .stApp { background-color: #0a0e1a; color: #c8d8e8; }
    .main .block-container { padding-top: 2rem; }

    /* Pipeline badge */
    .pipeline-badge {
        background: rgba(96,196,255,0.08);
        border: 1px solid rgba(96,196,255,0.25);
        border-radius: 8px;
        padding: 10px 16px;
        font-family: 'Courier New', monospace;
        font-size: 13px;
        color: #60c4ff;
        margin-bottom: 20px;
    }

    /* Score card */
    .score-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(96,196,255,0.15);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        margin-bottom: 16px;
    }
    .score-number { font-size: 52px; font-weight: 700; line-height: 1; }
    .score-label  { font-size: 11px; letter-spacing: 2px; color: #9ab; margin-bottom: 10px; }

    /* Keyword tags */
    .tag-match   { background: rgba(0,229,160,0.12); border: 1px solid rgba(0,229,160,0.35);
                   color: #00e5a0; border-radius: 6px; padding: 3px 10px;
                   font-size: 12px; margin: 3px; display: inline-block; }
    .tag-missing { background: rgba(255,95,126,0.12); border: 1px solid rgba(255,95,126,0.35);
                   color: #ff5f7e; border-radius: 6px; padding: 3px 10px;
                   font-size: 12px; margin: 3px; display: inline-block; }

    /* Section header */
    .section-header {
        font-size: 11px; letter-spacing: 2px; color: #60c4ff;
        text-transform: uppercase; margin-bottom: 12px;
        border-bottom: 1px solid rgba(96,196,255,0.2);
        padding-bottom: 6px;
    }

    /* Verdict box */
    .verdict-box {
        background: rgba(96,196,255,0.05);
        border: 1px solid rgba(96,196,255,0.2);
        border-radius: 10px;
        padding: 18px 22px;
        font-style: italic;
        font-size: 15px;
        color: #e0f0ff;
        line-height: 1.7;
    }

    /* Stmetric override */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(96,196,255,0.15);
        border-radius: 10px;
        padding: 16px;
    }

    /* Text area */
    .stTextArea textarea {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(96,196,255,0.2) !important;
        color: #c8d8e8 !important;
        font-family: 'Courier New', monospace !important;
        font-size: 13px !important;
    }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #1a6fff, #00e5a0) !important;
        color: #0a0e1a !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 14px 32px !important;
        font-size: 15px !important;
        width: 100%;
        letter-spacing: 0.5px;
    }
    .stButton > button:hover { opacity: 0.9; transform: translateY(-1px); }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def grade_color(grade):
    if not grade:
        return "#9ab"
    if grade.startswith("A"): return "#00e5a0"
    if grade.startswith("B"): return "#60c4ff"
    if grade.startswith("C"): return "#f5a623"
    return "#ff5f7e"

def label_emoji(label):
    return {"STRONG_MATCH": "🟢", "GOOD_MATCH": "🔵",
            "PARTIAL_MATCH": "🟡", "WEAK_MATCH": "🔴"}.get(label, "⚪")

def call_api(resume, jd):
    """POST to Flask API /api/score"""
    try:
        resp = requests.post(
            f"{API_BASE}/score",
            json={"resume": resume, "job_description": jd},
            timeout=60
        )
        if resp.status_code == 200:
            return resp.json(), None
        else:
            err = resp.json().get("error", f"HTTP {resp.status_code}")
            return None, err
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to Flask API. Is it running? → `python app.py`"
    except Exception as e:
        return None, str(e)

def check_api_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.status_code == 200, r.json() if r.status_code == 200 else {}
    except:
        return False, {}


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 Resume Score Checker")
    st.markdown("---")

    # API Health
    healthy, health_data = check_api_health()
    if healthy:
        st.success("✅ Flask API: Online")
        st.caption(f"Model: `{health_data.get('model', 'Llama-3')}`")
        st.caption(f"Device: `{health_data.get('device', 'N/A')}`")
    else:
        st.error("🔴 Flask API: Offline")
        st.caption("Start the API:\n```\ncd flask_api\npython app.py\n```")

    st.markdown("---")
    st.markdown("**Pipeline Info**")
    st.code("""from transformers import pipeline

scorer = pipeline(
  "text-classification",
  model="meta-llama/
  Meta-Llama-3-8B-Instruct"
)""", language="python")

    st.markdown("---")
    st.markdown("**Labels**")
    for label, emoji in [
        ("STRONG_MATCH",  "🟢"),
        ("GOOD_MATCH",    "🔵"),
        ("PARTIAL_MATCH", "🟡"),
        ("WEAK_MATCH",    "🔴"),
    ]:
        st.markdown(f"{emoji} `{label}`")

    st.markdown("---")
    st.caption("Built with Llama-3 · HuggingFace Transformers · Flask · Streamlit")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PAGE
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:8px'>
  <span style='font-size:28px;font-weight:700;color:#fff'>Resume Score Checker</span><br/>
  <span style='font-size:12px;color:#60c4ff;letter-spacing:2px'>
    LLAMA-3 · TRANSFORMERS PIPELINE · FLASK API
  </span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="pipeline-badge">
  <b>from</b> transformers <b>import</b> pipeline &nbsp;·&nbsp;
  scorer = pipeline(<span style="color:#00e5a0">"text-classification"</span>,
  model=<span style="color:#00e5a0">"meta-llama/Meta-Llama-3-8B-Instruct"</span>)
</div>
""", unsafe_allow_html=True)

# ── Input columns
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-header">📄 RESUME INPUT</div>', unsafe_allow_html=True)
    resume_text = st.text_area(
        label="resume", label_visibility="collapsed",
        placeholder="Paste your full resume text here...\n\nName, skills, experience, education...",
        height=280, key="resume_input"
    )

with col2:
    st.markdown('<div class="section-header">📋 JOB DESCRIPTION</div>', unsafe_allow_html=True)
    jd_text = st.text_area(
        label="jd", label_visibility="collapsed",
        placeholder="Paste the job description here...\n\nRole, requirements, responsibilities...",
        height=280, key="jd_input"
    )

st.markdown("<br/>", unsafe_allow_html=True)

# ── Run button
if st.button("▶  RUN PIPELINE  ·  scorer(resume, jd)"):

    if not resume_text.strip():
        st.error("⚠ Please paste your resume text.")
    elif not jd_text.strip():
        st.error("⚠ Please paste the job description.")
    elif len(resume_text.strip()) < 100:
        st.error("⚠ Resume too short — paste the full resume.")
    else:
        # ── Pipeline steps progress
        steps = [
            "Loading meta-llama/Llama-3 pipeline...",
            "Tokenizing resume input...",
            "Tokenizing JD input...",
            "Running text-classification forward pass...",
            "Extracting logits & confidence scores...",
            "Mapping labels to output classes...",
            "Generating analysis report...",
        ]
        progress = st.progress(0, text=steps[0])
        for i, step in enumerate(steps):
            time.sleep(0.35)
            progress.progress((i + 1) / len(steps), text=step)

        # ── API call
        with st.spinner("Calling Flask API..."):
            result, error = call_api(resume_text, jd_text)

        progress.empty()

        if error:
            st.error(f"Pipeline Error: {error}")
        else:
            st.success(f"✅ Pipeline complete in {result.get('processing_time_ms', '?')}ms")

            # ── Pipeline output banner
            label = result.get("pipeline_label", "")
            conf  = result.get("pipeline_confidence", 0)
            st.markdown(f"""
            <div style="background:rgba(96,196,255,0.04);border:1px solid rgba(96,196,255,0.2);
                        border-radius:10px;padding:14px 20px;font-family:monospace;font-size:13px;margin:16px 0">
                <span style="color:#556">&gt;&gt;&gt; </span>
                <span style="color:#9ab">scorer(resume, jd)</span><br/>
                <span style="color:#556">[{{</span>
                <span style="color:#60c4ff">'label'</span>: <span style="color:#00e5a0">'{label}'</span>,
                &nbsp;<span style="color:#60c4ff">'score'</span>: <span style="color:#f5a623">{conf:.4f}</span>
                <span style="color:#556">}}]</span>
            </div>
            """, unsafe_allow_html=True)

            # ── Score metrics row
            c1, c2, c3, c4 = st.columns(4)
            score = result.get("overall_score", 0)
            grade = result.get("grade", "?")
            gc    = grade_color(grade)

            with c1:
                st.metric("Overall Score", f"{score}/100")
            with c2:
                st.metric("Grade", grade)
            with c3:
                st.metric("ATS Score", f"{result.get('ats_score', 0)}/100")
            with c4:
                st.metric("Confidence", f"{conf*100:.1f}%")

            # ── Dimension scores
            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">DIMENSION SCORES</div>', unsafe_allow_html=True)
            d1, d2, d3, d4 = st.columns(4)
            with d1: st.metric("🔍 Keyword Match",   f"{result.get('keyword_score', 0)}/100")
            with d2: st.metric("💼 Experience",       f"{result.get('experience_score', 0)}/100")
            with d3: st.metric("🛠 Skills Match",     f"{result.get('skills_score', 0)}/100")
            with d4: st.metric("🤖 ATS Friendly",     f"{result.get('ats_score', 0)}/100")

            # ── Progress bars
            for dim_label, key in [
                ("Keyword Match", "keyword_score"),
                ("Experience Match", "experience_score"),
                ("Skills Match", "skills_score"),
                ("ATS Compatibility", "ats_score"),
            ]:
                val = result.get(key, 0)
                st.markdown(f"**{dim_label}** — `{val}/100`")
                st.progress(val / 100)

            # ── Keywords
            st.markdown("<br/>", unsafe_allow_html=True)
            kc1, kc2 = st.columns(2)

            with kc1:
                st.markdown('<div class="section-header">✅ MATCHED KEYWORDS</div>', unsafe_allow_html=True)
                tags = " ".join([f'<span class="tag-match">{kw}</span>'
                                 for kw in result.get("matched_keywords", [])])
                st.markdown(tags or "<i>None</i>", unsafe_allow_html=True)

            with kc2:
                st.markdown('<div class="section-header">❌ MISSING KEYWORDS</div>', unsafe_allow_html=True)
                tags = " ".join([f'<span class="tag-missing">{kw}</span>'
                                 for kw in result.get("missing_keywords", [])])
                st.markdown(tags or "<i>None</i>", unsafe_allow_html=True)

            # ── Strengths & Improvements
            st.markdown("<br/>", unsafe_allow_html=True)
            sc1, sc2 = st.columns(2)

            with sc1:
                st.markdown('<div class="section-header">💪 STRENGTHS</div>', unsafe_allow_html=True)
                for s in result.get("strengths", []):
                    st.markdown(f"▲ {s}")

            with sc2:
                st.markdown('<div class="section-header">🔧 IMPROVEMENTS NEEDED</div>', unsafe_allow_html=True)
                for imp in result.get("improvements", []):
                    st.markdown(f"→ {imp}")

            # ── HR Verdict
            st.markdown("<br/>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">🎯 HR VERDICT</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="verdict-box">"{result.get('hr_verdict', '')}"</div>
            """, unsafe_allow_html=True)

            # ── Raw JSON expander
            with st.expander("📦 Raw API Response (JSON)"):
                st.json(result)

            # ── Download
            st.download_button(
                "⬇ Download Full Report (JSON)",
                data=json.dumps(result, indent=2),
                file_name="resume_score_report.json",
                mime="application/json"
            )

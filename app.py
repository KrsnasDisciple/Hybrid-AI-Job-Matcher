import os
import time
import streamlit as st

try:
    if "GEMINI_API_KEY" in st.secrets and "GEMINI_API_KEY" not in os.environ:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

from src.db import DB_PATH, build_database
from src.extractor import extract_preferences
from src.retriever import filter_jobs_sql, rank_jobs_hybrid, build_query_text
from src.explainer import explain_top_jobs, format_stipend

st.set_page_config(page_title="Hybrid AI Job Matcher", layout="wide")

if not os.path.exists(DB_PATH):
    with st.spinner("Initializing job index..."):
        build_database()

st.title("Hybrid AI Job Matcher")
st.caption("Structured preference extraction, deterministic SQL filtering, and BM25 + Vector RRF ranking")

PRESETS = {
    "Custom": "",
    "Fintech exclusion + Stripe override (Remote)": (
        "Looking for backend or AI internships. WFH only, strictly no banking/payments except Stripe."
    ),
    "Stipend floor + conditional YC unpaid": (
        "Want backend roles paying at least 40k. No unpaid roles unless it's a YC startup."
    ),
    "Custom unpaid exception (LLM fallback)": (
        "Looking for AI/ML research roles. Remote only. Unpaid is fine if founder is ex-Google."
    ),
}

default_resume = (
    "B.Tech student at IIT BHU. Built a Node.js API Gateway with Redis/Lua "
    "and a C++ SQL Query Planner. Skills: C++, Python, Node.js, SQL, Redis, Lua."
)

st.sidebar.header("Query Options")
selected_preset = st.sidebar.selectbox("Sample queries", list(PRESETS.keys()), index=1)
include_explanations = st.sidebar.checkbox("Generate grounded explanations", value=True)

col1, col2 = st.columns(2)
with col1:
    resume_text = st.text_area("Candidate Profile / Resume", value=default_resume, height=150)
with col2:
    default_msg = PRESETS[selected_preset] or "Remote backend internships paying at least 50k, avoid edtech."
    user_message = st.text_area("Preferences & Constraints", value=default_msg, height=150)

if st.button("Search Roles", type="primary"):
    if not resume_text.strip() or not user_message.strip():
        st.error("Both profile and preferences are required.")
    else:
        try:
            t0 = time.perf_counter()

            with st.spinner("Extracting constraints..."):
                prefs = extract_preferences(resume_text, user_message)

            with st.spinner("Filtering and ranking candidates..."):
                surviving, drops, fail_open = filter_jobs_sql(prefs)
                query_text = build_query_text(resume_text, prefs)
                candidates = rank_jobs_hybrid(surviving, query_text, top_k=5)

            rejected = []
            if include_explanations and len(candidates) > 0:
                with st.spinner("Generating match explanations..."):
                    matches, rejected = explain_top_jobs(
                        resume_text, candidates, prefs, fail_open, final_k=3
                    )
            else:
                matches = candidates[:3]
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

        elapsed = round(time.perf_counter() - t0, 2)
        st.success(f"Completed in {elapsed}s — {len(surviving)} / 30 roles passed hard constraints")

        with st.expander("Query Trace (Extracted Schema & Filter Drops)", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Extracted Preferences")
                st.json(prefs.model_dump())
            with c2:
                st.subheader("Filter Drop Breakdown")
                st.write(drops)
                st.write("LLM unpaid fallback active:", fail_open)
                if len(rejected) > 0:
                    st.write("Filtered in verification pass:", rejected)

        if len(matches) == 0:
            st.warning("No roles matched all constraints. Try relaxing one filter.")
        else:
            for idx in range(len(matches)):
                m = matches[idx]
                stipend = format_stipend(m["stipend_inr"])
                loc = "Remote" if m["remote"] == 1 else m["location"]
                yc_tag = " | YC" if m["is_yc_backed"] == 1 else ""

                with st.container(border=True):
                    st.markdown(f"### {idx + 1}. {m['title']} — {m['company']}")
                    st.caption(f"{m['industry']} | {loc} | {stipend}{yc_tag}")
                    st.caption(
                        f"RRF: `{m['rrf_score']}` | Cosine: `{m['vector_score']}` | BM25: `{m['bm25_score']}`"
                    )
                    if "why_fit" in m:
                        st.markdown(f"**Matched skills:** {', '.join(m['matched_skills'])}")
                        st.markdown(f"**Fit:** {m['why_fit']}")
                        st.markdown(f"**Gaps:** {m['whats_missing']}")
                    else:
                        st.markdown(f"**Skills:** {m['skills']}")
                        st.markdown(f"**Summary:** {m['description']}")

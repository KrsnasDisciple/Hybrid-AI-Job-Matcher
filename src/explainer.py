import time
from dotenv import load_dotenv
from google import genai

from src.schemas import MatchExplanation
from src.extractor import extract_preferences
from src.retriever import filter_jobs_sql, rank_jobs_hybrid, build_query_text

load_dotenv()
client = genai.Client()


def format_stipend(stipend_inr):
    if stipend_inr == -1:
        return "Paid (undisclosed)"
    if stipend_inr == 0:
        return "Unpaid"
    return "INR " + str(stipend_inr) + "/month"


def explain_single_job(resume_text, job, prefs, needs_llm_unpaid_check):
    stipend_str = format_stipend(job["stipend_inr"])
    exceptions_str = ", ".join(prefs.unpaid_exceptions) if len(prefs.unpaid_exceptions) > 0 else "None"

    prompt = f"""
Evaluate candidate fit for a single job listing.

Rules:
1. reasoning: Verify role fit and any unpaid exception condition.
2. passes_exception_check: True if the role is paid. If unpaid and needs_llm_unpaid_check is True, set True only if the description matches [{exceptions_str}].
3. matched_skills: Only skills explicitly present in the resume that overlap with this job.
4. why_fit: 2 concise sentences referencing concrete projects or skills from the resume.
5. whats_missing: Missing required skills. If stipend is "Paid (undisclosed)", note that compensation should be confirmed during screening.

NEEDS_LLM_UNPAID_CHECK: {needs_llm_unpaid_check}

RESUME:
{resume_text}

JOB:
Title: {job["title"]}
Company: {job["company"]}
Industry: {job["industry"]}
Remote: {"Yes" if job["remote"] == 1 else "No"}
Stipend: {stipend_str}
YC Backed: {"Yes" if job["is_yc_backed"] == 1 else "No"}
Required Skills: {job["skills"]}
Description: {job["description"]}
"""

    interaction = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": MatchExplanation.model_json_schema(),
        },
    )
    return MatchExplanation.model_validate_json(interaction.output_text)


def explain_top_jobs(resume_text, ranked_jobs, prefs, needs_llm_unpaid_check, final_k=3):
    final_matches = []
    rejected = []

    for i in range(len(ranked_jobs)):
        if len(final_matches) == final_k:
            break

        job = ranked_jobs[i]
        exp = explain_single_job(resume_text, job, prefs, needs_llm_unpaid_check)

        if needs_llm_unpaid_check and job["paid"] == 0 and not exp.passes_exception_check:
            rejected.append(job["company"])
            continue

        entry = dict(job)
        entry["matched_skills"] = exp.matched_skills
        entry["why_fit"] = exp.why_fit
        entry["whats_missing"] = exp.whats_missing
        final_matches.append(entry)
        time.sleep(1.0)

    return final_matches, rejected


if __name__ == "__main__":
    sample_resume = (
        "B.Tech student at IIT BHU. Built a Node.js API Gateway with Redis/Lua "
        "and a C++ SQL Query Planner. Skills: C++, Python, Node.js, SQL, Redis, Lua."
    )
    user_msg = "Looking for AI/ML research roles. Remote only. Unpaid is fine if founder is ex-Google."

    t0 = time.perf_counter()
    prefs = extract_preferences(sample_resume, user_msg)
    surviving, drops, fail_open = filter_jobs_sql(prefs)
    query_text = build_query_text(sample_resume, prefs)
    candidates = rank_jobs_hybrid(surviving, query_text, top_k=5)
    matches, rejected = explain_top_jobs(sample_resume, candidates, prefs, fail_open, final_k=3)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    print(f"Completed in {elapsed_ms} ms | Drops: {drops} | Filtered in verification: {rejected}")
    for idx in range(len(matches)):
        m = matches[idx]
        print(f"\n#{idx + 1}: {m['title']} @ {m['company']} ({format_stipend(m['stipend_inr'])})")
        print("  Matched:", m["matched_skills"])
        print("  Fit:    ", m["why_fit"])
        print("  Gaps:   ", m["whats_missing"])

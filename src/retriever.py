import json
import sqlite3
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from src.db import DB_PATH, EMBED_DIM, normalize_vector
from src.extractor import extract_preferences

load_dotenv()
client = genai.Client()

RRF_K = 60


def clean_words(text):
    text = text.lower()
    for ch in [",", ".", "|", "(", ")", "/", "-", ":"]:
        text = text.replace(ch, " ")
    return text.split()


def get_query_embedding(query_text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query_text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    return np.array(normalize_vector(response.embeddings[0].values), dtype=np.float32)


def has_yc_exception(unpaid_exceptions):
    for item in unpaid_exceptions:
        low = item.lower()
        if "yc" in low or "y combinator" in low:
            return True
    return False


def filter_jobs_sql(prefs):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    conditions = []
    params = []

    yc_allowed = has_yc_exception(prefs.unpaid_exceptions)
    # Fail open when unpaid exception cannot be evaluated from SQL columns alone
    needs_llm_unpaid_check = False
    if prefs.unpaid_policy == "conditional" and not yc_allowed:
        needs_llm_unpaid_check = True

    if prefs.must_be_remote:
        conditions.append("remote = 1")

    if prefs.unpaid_policy == "strict_forbid":
        conditions.append("paid = 1")
    elif prefs.unpaid_policy == "conditional" and yc_allowed:
        conditions.append("(paid = 1 OR is_yc_backed = 1)")

    if prefs.min_stipend_inr != -1:
        if prefs.unpaid_policy == "conditional" and yc_allowed:
            conditions.append("(stipend_inr >= ? OR stipend_inr = -1 OR (paid = 0 AND is_yc_backed = 1))")
        elif needs_llm_unpaid_check:
            conditions.append("(stipend_inr >= ? OR stipend_inr = -1 OR paid = 0)")
        else:
            conditions.append("(stipend_inr >= ? OR stipend_inr = -1)")
        params.append(prefs.min_stipend_inr)

    for ind in prefs.excluded_industries:
        if len(prefs.allowed_company_exceptions) > 0:
            placeholders = ", ".join(["?"] * len(prefs.allowed_company_exceptions))
            conditions.append(
                "(LOWER(industry) != ? OR LOWER(company) IN (" + placeholders + "))"
            )
            params.append(ind.lower())
            for comp in prefs.allowed_company_exceptions:
                params.append(comp.lower())
        else:
            conditions.append("LOWER(industry) != ?")
            params.append(ind.lower())

    sql = "SELECT * FROM jobs"
    if len(conditions) > 0:
        sql = sql + " WHERE " + " AND ".join(conditions)

    rows = cur.execute(sql, params).fetchall()
    surviving_jobs = []
    for i in range(len(rows)):
        surviving_jobs.append(dict(rows[i]))

    all_rows = cur.execute("SELECT * FROM jobs").fetchall()
    drop_counts = count_drop_reasons(all_rows, prefs, yc_allowed, needs_llm_unpaid_check)

    conn.close()
    return surviving_jobs, drop_counts, needs_llm_unpaid_check


def count_drop_reasons(all_rows, prefs, yc_allowed, needs_llm_unpaid_check):
    reasons = {
        "onsite_only": 0,
        "low_stipend": 0,
        "unpaid": 0,
        "excluded_industry": 0,
    }

    excluded_set = set()
    for ind in prefs.excluded_industries:
        excluded_set.add(ind.lower())

    allowed_comp_set = set()
    for comp in prefs.allowed_company_exceptions:
        allowed_comp_set.add(comp.lower())

    for row in all_rows:
        if prefs.must_be_remote and row["remote"] == 0:
            reasons["onsite_only"] += 1

        if prefs.unpaid_policy == "strict_forbid" and row["paid"] == 0:
            reasons["unpaid"] += 1
        elif prefs.unpaid_policy == "conditional" and yc_allowed:
            if row["paid"] == 0 and row["is_yc_backed"] == 0:
                reasons["unpaid"] += 1

        if prefs.min_stipend_inr != -1:
            is_allowed_unpaid = (
                (prefs.unpaid_policy == "conditional" and yc_allowed and row["paid"] == 0 and row["is_yc_backed"] == 1)
                or (needs_llm_unpaid_check and row["paid"] == 0)
            )
            if row["stipend_inr"] != -1 and row["stipend_inr"] < prefs.min_stipend_inr and not is_allowed_unpaid:
                reasons["low_stipend"] += 1

        if row["industry"].lower() in excluded_set and row["company"].lower() not in allowed_comp_set:
            reasons["excluded_industry"] += 1

    return reasons


def rank_jobs_hybrid(jobs, query_text, top_k=3):
    if len(jobs) == 0:
        return []

    query_vec = get_query_embedding(query_text)
    vec_pairs = []
    for i in range(len(jobs)):
        job_vec = np.array(json.loads(jobs[i]["embedding_json"]), dtype=np.float32)
        cos_sim = float(np.dot(query_vec, job_vec))
        vec_pairs.append((cos_sim, i))

    vec_pairs.sort(reverse=True)
    vec_rank = {}
    vec_score = {}
    for rank_idx in range(len(vec_pairs)):
        score, job_idx = vec_pairs[rank_idx]
        vec_rank[job_idx] = rank_idx + 1
        vec_score[job_idx] = score

    corpus = []
    for i in range(len(jobs)):
        full_text = jobs[i]["title"] + " " + jobs[i]["skills"] + " " + jobs[i]["description"]
        corpus.append(clean_words(full_text))

    bm25 = BM25Okapi(corpus)
    bm25_scores = bm25.get_scores(clean_words(query_text))

    bm25_pairs = []
    for i in range(len(jobs)):
        bm25_pairs.append((float(bm25_scores[i]), i))

    bm25_pairs.sort(reverse=True)
    bm25_rank = {}
    bm25_score = {}
    for rank_idx in range(len(bm25_pairs)):
        score, job_idx = bm25_pairs[rank_idx]
        bm25_rank[job_idx] = rank_idx + 1
        bm25_score[job_idx] = score

    rrf_pairs = []
    for i in range(len(jobs)):
        rrf = (1.0 / (RRF_K + vec_rank[i])) + (1.0 / (RRF_K + bm25_rank[i]))
        rrf_pairs.append((rrf, i))

    rrf_pairs.sort(reverse=True)

    top_results = []
    limit = min(top_k, len(rrf_pairs))
    for k in range(limit):
        rrf, job_idx = rrf_pairs[k]
        job_copy = dict(jobs[job_idx])
        job_copy["vector_score"] = round(vec_score[job_idx], 4)
        job_copy["bm25_score"] = round(bm25_score[job_idx], 4)
        job_copy["rrf_score"] = round(rrf, 5)
        top_results.append(job_copy)

    return top_results


def build_query_text(resume_text, prefs):
    roles = ", ".join(prefs.target_roles)
    skills = ", ".join(prefs.core_skills)
    return "Target roles: " + roles + " | Skills: " + skills + " | Resume: " + resume_text


if __name__ == "__main__":
    sample_resume = (
        "B.Tech student at IIT BHU. Built a Node.js API Gateway with Redis/Lua "
        "and a C++ SQL Query Planner. Skills: C++, Python, Node.js, SQL, Redis, Lua."
    )
    test_messages = [
        "Looking for backend or AI internships. WFH only, strictly no banking/payments except Stripe.",
        "Want backend roles paying at least 40k. No unpaid roles unless it's a YC startup.",
        "Looking for AI/ML research roles. Remote only. Unpaid is fine if founder is ex-Google.",
    ]

    for i in range(len(test_messages)):
        msg = test_messages[i]
        print(f"\nQuery {i + 1}: {msg}")
        prefs = extract_preferences(sample_resume, msg)
        surviving, drops, fail_open = filter_jobs_sql(prefs)
        print("Passed SQL:", len(surviving), "/ 30 | LLM fallback:", fail_open, "| Drops:", drops)

        query_text = build_query_text(sample_resume, prefs)
        top_jobs = rank_jobs_hybrid(surviving, query_text, top_k=3)
        for rank in range(len(top_jobs)):
            j = top_jobs[rank]
            print(
                f"  #{rank + 1}: {j['title']} @ {j['company']} "
                f"(RRF={j['rrf_score']}, Cos={j['vector_score']}, BM25={j['bm25_score']})"
            )

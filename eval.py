import json
import sqlite3
import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

from src.db import DB_PATH, EMBED_DIM, normalize_vector
from src.schemas import UserPreferences
from src.retriever import RRF_K, filter_jobs_sql, clean_words, has_yc_exception
from src.extractor import extract_preferences

load_dotenv()
client = genai.Client()

RUN_LLM_EXTRACTOR_EVAL = False

EVAL_CASES = [
    {
        "name": "Remote Backend/AI, exclude fintech",
        "query": "Backend or AI intern, Python Node.js Redis SQL. Remote WFH only, strictly no fintech banking payments, paid only.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Backend Intern", "AI Intern"],
            core_skills=["Python", "Node.js", "Redis", "SQL"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=["fintech"], allowed_company_exceptions=[]
        ),
        "relevant_ids": {2, 7, 8, 9, 11, 19, 24},
    },
    {
        "name": "Exclude fintech with Stripe exception",
        "query": "Distributed systems backend intern, API gateways Redis Node.js Python. Remote only, paid only, no fintech except Stripe.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Backend Infrastructure Intern"],
            core_skills=["Python", "Node.js", "Redis", "API Gateways"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=["fintech"], allowed_company_exceptions=["Stripe"]
        ),
        "relevant_ids": {14, 7, 9, 11, 8},
    },
    {
        "name": "C++ / Systems (>= 60k)",
        "query": "C++ low latency systems database query optimizer algorithms intern. Paid at least 60k.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Systems Intern", "Database Intern"],
            core_skills=["C++", "SQL", "Algorithms", "Data Structures"],
            must_be_remote=False, min_stipend_inr=60000, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {8, 16, 22, 7, 9, 14},
    },
    {
        "name": "Remote Paid LLM/AI, exclude edtech",
        "query": "LLM APIs structured outputs embeddings RAG Python FastAPI intern. Remote paid only, avoid edtech.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["AI Intern", "LLM Engineer"],
            core_skills=["Python", "FastAPI", "LLM APIs", "Embeddings", "SQL"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=["edtech"], allowed_company_exceptions=[]
        ),
        "relevant_ids": {2, 24, 17, 7, 9},
    },
    {
        "name": "Min 40k, conditional YC unpaid",
        "query": "AI agent or backend intern Python FastAPI SQL LLM tool calling. At least 40k stipend, no unpaid unless YC startup.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["AI Agent Intern", "Backend Intern"],
            core_skills=["Python", "FastAPI", "SQL", "LLM APIs"],
            must_be_remote=False, min_stipend_inr=40000, unpaid_policy="conditional",
            unpaid_exceptions=["YC startup"], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {1, 2, 3, 7, 8, 9, 11, 13, 14, 19, 24},
    },
    {
        "name": "Remote Paid React Frontend",
        "query": "Frontend React JavaScript CSS Tailwind web developer intern. Remote only, paid only.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Frontend Intern", "Full-Stack Intern"],
            core_skills=["React", "JavaScript", "CSS", "HTML", "Tailwind"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {28, 12},
    },
    {
        "name": "Clinical NLP, Remote Paid",
        "query": "Healthcare clinical NLP LLM structured outputs Python SQL intern. Remote paid only.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["NLP Intern", "AI Intern"],
            core_skills=["Python", "NLP", "LLM APIs", "SQL"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {24, 2},
    },
    {
        "name": "Search & Ranking (>= 60k, exclude fintech)",
        "query": "Search ranking embeddings Python C++ Redis SQL backend intern. Paid 60k+, no fintech.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Search Engineer", "Backend Intern"],
            core_skills=["Python", "C++", "Embeddings", "Redis", "SQL"],
            must_be_remote=False, min_stipend_inr=60000, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=["fintech"], allowed_company_exceptions=[]
        ),
        "relevant_ids": {1, 2, 22, 7, 8, 9},
    },
    {
        "name": "Remote Fintech Payments (>= 50k)",
        "query": "Fintech payments UPI checkout risk modeling Python Go Node.js Redis intern. Remote, paid 50k+.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Payments Backend Intern", "Fintech Intern"],
            core_skills=["Python", "Node.js", "Redis", "SQL", "Microservices"],
            must_be_remote=True, min_stipend_inr=50000, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {14, 15, 17},
    },
    {
        "name": "PyTorch / ML Training (>= 70k)",
        "query": "Machine Learning PyTorch Transformers NLP GPU inference Python intern. Paid at least 70k, no unpaid.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["ML Engineer Intern"],
            core_skills=["Python", "PyTorch", "Transformers", "NLP"],
            must_be_remote=False, min_stipend_inr=70000, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {5, 1, 22},
    },
    {
        "name": "Multi-industry exclusion (consulting, edtech, fintech)",
        "query": "Remote backend developer Python Node.js PostgreSQL Redis Docker. Paid only, no consulting, no edtech, no fintech.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["Backend Intern"],
            core_skills=["Python", "Node.js", "PostgreSQL", "Redis", "Docker"],
            must_be_remote=True, min_stipend_inr=-1, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=["consulting", "edtech", "fintech"],
            allowed_company_exceptions=[]
        ),
        "relevant_ids": {2, 7, 8, 9, 11, 23, 24},
    },
    {
        "name": "Remote Paid UI/UX Design (>= 35k)",
        "query": "UI/UX product designer Figma wireframing design systems prototyping intern. Remote, paid 35k+.",
        "prefs": UserPreferences(
            reasoning="eval", target_roles=["UI/UX Design Intern"],
            core_skills=["Figma", "Wireframing", "Prototyping", "Design Systems"],
            must_be_remote=True, min_stipend_inr=35000, unpaid_policy="strict_forbid",
            unpaid_exceptions=[], excluded_industries=[], allowed_company_exceptions=[]
        ),
        "relevant_ids": {27, 12},
    },
]


def load_all_jobs():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM jobs").fetchall()
    conn.close()

    jobs = []
    for r in rows:
        j = dict(r)
        j["vec"] = np.array(json.loads(j["embedding_json"]), dtype=np.float32)
        jobs.append(j)
    return jobs


def batch_embed_queries(queries):
    resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=queries,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBED_DIM,
        ),
    )
    vecs = []
    for emb in resp.embeddings:
        vecs.append(np.array(normalize_vector(emb.values), dtype=np.float32))
    return vecs


def is_dealbreaker_violation(job, prefs):
    if prefs.must_be_remote and job["remote"] == 0:
        return True

    yc_ok = has_yc_exception(prefs.unpaid_exceptions)
    if prefs.unpaid_policy == "strict_forbid" and job["paid"] == 0:
        return True
    if prefs.unpaid_policy == "conditional" and yc_ok:
        if job["paid"] == 0 and job["is_yc_backed"] == 0:
            return True

    if prefs.min_stipend_inr != -1:
        allowed_yc_unpaid = (
            prefs.unpaid_policy == "conditional" and yc_ok and job["paid"] == 0 and job["is_yc_backed"] == 1
        )
        if job["stipend_inr"] != -1 and job["stipend_inr"] < prefs.min_stipend_inr and not allowed_yc_unpaid:
            return True

    excluded = [ind.lower() for ind in prefs.excluded_industries]
    allowed_comps = [c.lower() for c in prefs.allowed_company_exceptions]
    if job["industry"].lower() in excluded and job["company"].lower() not in allowed_comps:
        return True

    return False


def run_bm25_only(jobs, query_text, top_k=3):
    corpus = []
    for j in jobs:
        corpus.append(clean_words(j["title"] + " " + j["skills"] + " " + j["description"]))
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(clean_words(query_text))

    pairs = []
    for i in range(len(jobs)):
        pairs.append((float(scores[i]), i))
    pairs.sort(reverse=True)
    return [jobs[idx] for _, idx in pairs[:top_k]]


def run_vector_only(jobs, query_vec, top_k=3):
    pairs = []
    for i in range(len(jobs)):
        sim = float(np.dot(query_vec, jobs[i]["vec"]))
        pairs.append((sim, i))
    pairs.sort(reverse=True)
    return [jobs[idx] for _, idx in pairs[:top_k]]


def run_hybrid_sql_rrf(prefs, query_text, query_vec, top_k=3):
    surviving, _, _ = filter_jobs_sql(prefs)
    if len(surviving) == 0:
        return []

    for j in surviving:
        j["vec"] = np.array(json.loads(j["embedding_json"]), dtype=np.float32)

    vec_pairs = []
    for i in range(len(surviving)):
        vec_pairs.append((float(np.dot(query_vec, surviving[i]["vec"])), i))
    vec_pairs.sort(reverse=True)
    vec_rank = {}
    for r in range(len(vec_pairs)):
        vec_rank[vec_pairs[r][1]] = r + 1

    corpus = []
    for j in surviving:
        corpus.append(clean_words(j["title"] + " " + j["skills"] + " " + j["description"]))
    bm25 = BM25Okapi(corpus)
    b_scores = bm25.get_scores(clean_words(query_text))
    bm25_pairs = []
    for i in range(len(surviving)):
        bm25_pairs.append((float(b_scores[i]), i))
    bm25_pairs.sort(reverse=True)
    bm25_rank = {}
    for r in range(len(bm25_pairs)):
        bm25_rank[bm25_pairs[r][1]] = r + 1

    rrf_pairs = []
    for i in range(len(surviving)):
        score = (1.0 / (RRF_K + vec_rank[i])) + (1.0 / (RRF_K + bm25_rank[i]))
        rrf_pairs.append((score, i))
    rrf_pairs.sort(reverse=True)
    return [surviving[idx] for _, idx in rrf_pairs[:top_k]]


def evaluate_system(system_name, all_jobs, query_vecs):
    total_returned = 0
    total_violations = 0
    precision_sum = 0.0
    mrr_sum = 0.0
    latencies_ms = []

    for i in range(len(EVAL_CASES)):
        case = EVAL_CASES[i]
        prefs = case["prefs"]
        q_text = case["query"]
        q_vec = query_vecs[i]
        relevant_ids = case["relevant_ids"]

        t0 = time.perf_counter()
        if system_name == "BM25-Only":
            top3 = run_bm25_only(all_jobs, q_text, top_k=3)
        elif system_name == "Vector-Only":
            top3 = run_vector_only(all_jobs, q_vec, top_k=3)
        else:
            top3 = run_hybrid_sql_rrf(prefs, q_text, q_vec, top_k=3)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        hits = 0
        first_hit_rank = 0
        for rank in range(len(top3)):
            job = top3[rank]
            total_returned += 1

            if is_dealbreaker_violation(job, prefs):
                total_violations += 1
            elif job["id"] in relevant_ids:
                hits += 1
                if first_hit_rank == 0:
                    first_hit_rank = rank + 1

        if len(top3) > 0:
            precision_sum += hits / len(top3)
        if first_hit_rank > 0:
            mrr_sum += 1.0 / first_hit_rank

    n = len(EVAL_CASES)
    violation_pct = (total_violations / total_returned) * 100.0 if total_returned > 0 else 0.0
    precision_at_3 = (precision_sum / n) * 100.0
    mrr = mrr_sum / n
    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))

    return {
        "system": system_name,
        "violation_pct": round(violation_pct, 1),
        "precision_at_3": round(precision_at_3, 1),
        "mrr": round(mrr, 3),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
    }


def run_live_extractor_eval():
    resume = "IIT BHU student. Skills: C++, Python, Node.js, SQL, Redis."
    tests = [
        ("WFH only, no banking except Stripe.", True, -1, "allow_all", ["fintech"], ["Stripe"]),
        ("At least 40k stipend. No unpaid unless YC startup.", False, 40000, "conditional", [], []),
        ("Remote would be nice, avoid edtech, paid only.", False, -1, "strict_forbid", ["edtech"], []),
        ("Need 1L stipend, no consulting or fintech.", False, 100000, "allow_all", ["consulting", "fintech"], []),
    ]
    passed = 0
    for idx in range(len(tests)):
        msg, exp_rem, exp_stip, exp_unp, exp_ind, exp_comp = tests[idx]
        p = extract_preferences(resume, msg)
        ok = (
            p.must_be_remote == exp_rem
            and p.min_stipend_inr == exp_stip
            and p.unpaid_policy == exp_unp
            and set(p.excluded_industries) == set(exp_ind)
            and set([c.lower() for c in p.allowed_company_exceptions]) == set([c.lower() for c in exp_comp])
        )
        print(f"  Case {idx + 1}: {'PASS' if ok else 'FAIL'} | {msg}")
        if ok:
            passed += 1
        time.sleep(2.0)
    print(f"Extraction exact-match accuracy: {passed}/{len(tests)} ({round(passed / len(tests) * 100, 1)}%)")


if __name__ == "__main__":
    all_jobs = load_all_jobs()
    queries = [c["query"] for c in EVAL_CASES]
    query_vecs = batch_embed_queries(queries)

    systems = ["BM25-Only", "Vector-Only", "Hybrid (SQL+BM25+Vec)"]
    results = []
    for sys_name in systems:
        results.append(evaluate_system(sys_name, all_jobs, query_vecs))

    print(f"{'System':<24} | {'Violations':>10} | {'Prec@3':>8} | {'MRR':>6} | {'p50 ms':>7} | {'p95 ms':>7}")
    print("-" * 76)
    for r in results:
        print(
            f"{r['system']:<24} | {r['violation_pct']:>9}% | {r['precision_at_3']:>7}% | "
            f"{r['mrr']:>6} | {r['p50_ms']:>7} | {r['p95_ms']:>7}"
        )

    if RUN_LLM_EXTRACTOR_EVAL:
        run_live_extractor_eval()

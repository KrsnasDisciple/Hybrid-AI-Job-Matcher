import json
import sqlite3
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from src.jobs_data import JOBS

load_dotenv()
client = genai.Client()

DB_PATH = "jobs.db"
EMBED_DIM = 768


def normalize_vector(vec):
    arr = np.array(vec, dtype=np.float32)
    norm = np.linalg.norm(arr)
    if norm == 0:
        return arr.tolist()
    return (arr / norm).tolist()


def get_batch_embeddings(texts):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBED_DIM,
        ),
    )
    vectors = []
    for emb in response.embeddings:
        vectors.append(normalize_vector(emb.values))
    return vectors


def build_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS jobs")
    cur.execute("""
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY,
            title TEXT,
            company TEXT,
            industry TEXT,
            remote INTEGER,
            paid INTEGER,
            stipend_inr INTEGER,
            is_yc_backed INTEGER,
            location TEXT,
            skills TEXT,
            description TEXT,
            embedding_json TEXT
        )
    """)

    texts_to_embed = []
    for i in range(len(JOBS)):
        job = JOBS[i]
        text = (
            "Title: " + job["title"]
            + " | Industry: " + job["industry"]
            + " | Skills: " + job["skills"]
            + " | Work: " + job["description"]
        )
        texts_to_embed.append(text)

    all_vectors = []
    batch_size = 10
    for start in range(0, len(texts_to_embed), batch_size):
        end = start + batch_size
        batch_vecs = get_batch_embeddings(texts_to_embed[start:end])
        for v in batch_vecs:
            all_vectors.append(v)

    for i in range(len(JOBS)):
        job = JOBS[i]
        cur.execute(
            """
            INSERT INTO jobs (
                id, title, company, industry, remote, paid,
                stipend_inr, is_yc_backed, location, skills,
                description, embedding_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job["id"],
                job["title"],
                job["company"],
                job["industry"],
                job["remote"],
                job["paid"],
                job["stipend_inr"],
                job["is_yc_backed"],
                job["location"],
                job["skills"],
                job["description"],
                json.dumps(all_vectors[i]),
            ),
        )

    conn.commit()
    cur.execute("SELECT COUNT(*) FROM jobs")
    total_rows = cur.fetchone()[0]
    conn.close()
    print(f"Indexed {total_rows} jobs ({EMBED_DIM}-dim) into {DB_PATH}")


if __name__ == "__main__":
    build_database()

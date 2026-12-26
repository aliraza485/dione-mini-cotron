import json
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="Dione Mini-CotronAI")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "services.json"

with open(KB_PATH, "r", encoding="utf-8") as f:
    KB_DOCS = json.load(f)

_kb_embeddings = None


def get_embedding(text: str) -> np.ndarray:
    res = client.embeddings.create(model="text-embedding-3-small", input=text)
    vec = np.array(res.data[0].embedding, dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-10)


def get_kb_embeddings() -> np.ndarray:
    global _kb_embeddings
    if _kb_embeddings is None:
        texts = [f"{d['title']}: {d['content']}" for d in KB_DOCS]
        res = client.embeddings.create(model="text-embedding-3-small", input=texts)
        mat = np.array([item.embedding for item in res.data], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-10
        _kb_embeddings = mat / norms
    return _kb_embeddings


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


class LeadConfirmation(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=120)
    service: str = Field(..., min_length=2, max_length=100)
    preferred_time: str = Field(..., min_length=2, max_length=100)


@app.post("/api/chat")
def chat(req: ChatRequest):
    start = time.perf_counter()
    query = req.message.strip()

    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    # 1. Embed query & retrieve top chunks via cosine similarity
    kb_mat = get_kb_embeddings()
    q_vec = get_embedding(query)
    scores = kb_mat @ q_vec
    top_idx = np.argsort(scores)[::-1][:2]

    best_score = float(scores[top_idx[0]])
    top_docs = [KB_DOCS[i] for i in top_idx]
    context_text = "\n\n".join([f"[{d['title']}]\n{d['content']}" for d in top_docs])
    source_title = top_docs[0]["title"]

    # 2. Fast pre-LLM guardrail for clearly out-of-scope queries (unless booking intent)
    booking_keywords = ["book", "schedule", "consultation", "meeting", "email", "@", "call", "demo"]
    has_booking_hint = any(k in query.lower() for k in booking_keywords)

    if best_score < 0.25 and not has_booking_hint:
        latency_ms = round((time.perf_counter() - start) * 1000)
        return {
            "reply": (
                "I'm Dione Software's assistant, so I can only answer questions about "
                "our services (CotronAI, Business Process Automation, Drone-AI, Web Development, "
                "Graphic Design), location, hours, or booking a consultation."
            ),
            "intent": "out_of_scope",
            "guardrail_status": "REFUSED",
            "source_title": "None (below similarity threshold)",
            "similarity_score": round(best_score, 3),
            "latency_ms": latency_ms,
            "extracted_lead": None,
        }

    # 3. Call gpt-4o-mini with strict grounding + JSON schema output
    system_prompt = f"""You are Dione Mini-CotronAI, a helpful AI assistant for Dione Software (BIIT, 6th Road, Rawalpindi).
Answer strictly using the retrieved context below. Do not invent pricing, team members, or unverified facts.

Retrieved Context:
{context_text}

Return a single JSON object with these exact keys:
- "reply": Clear, concise answer (1-3 sentences). If extracting a lead, do not say the consultation is already booked; instead, ask the user to review and confirm the details in the card below.
- "intent": One of "service_qa", "lead_booking", or "out_of_scope".
- "guardrail_status": One of "GROUNDED", "LEAD_EXTRACTED", or "REFUSED".
- "extracted_lead": If the user wants to book a consultation/demo AND provides at least one detail (name, email, service, or preferred time), return an object with keys "name", "email", "service", "preferred_time" (use "" for missing fields). Otherwise return null.
"""

    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )

    try:
        parsed = json.loads(completion.choices[0].message.content)
    except Exception:
        parsed = {
            "reply": "Sorry, I had trouble formatting the response. Please try again.",
            "intent": "service_qa",
            "guardrail_status": "REFUSED",
            "extracted_lead": None,
        }

    latency_ms = round((time.perf_counter() - start) * 1000)

    return {
        "reply": parsed.get("reply", ""),
        "intent": parsed.get("intent", "service_qa"),
        "guardrail_status": parsed.get("guardrail_status", "GROUNDED"),
        "source_title": source_title,
        "similarity_score": round(best_score, 3),
        "latency_ms": latency_ms,
        "extracted_lead": parsed.get("extracted_lead"),
    }


@app.post("/api/confirm-lead")
def confirm_lead(lead: LeadConfirmation):
    if "@" not in lead.email or "." not in lead.email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")

    ref_id = f"DIONE-{str(uuid.uuid4())[:6].upper()}"
    return {
        "status": "confirmed",
        "reference_id": ref_id,
        "lead": lead.model_dump(),
    }
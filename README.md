# Dione Mini-CotronAI

A lightweight, serverless RAG assistant and structured lead-capture prototype tailored for **Dione Software** (CotronAI, Business Process Automation, Drone-AI, Web Development, and Graphic Design).

Built and deployed live on **Vercel** with a **FastAPI** backend and **OpenAI** (`gpt-4o-mini` + `text-embedding-3-small`).

## Key Features

- **Grounded RAG Chat:** Retrieves relevant Dione Software service context using in-memory NumPy cosine similarity over `text-embedding-3-small` embeddings, keeping answers strictly tied to the knowledge base.
- **Out-of-Scope Guardrail:** Enforces a cosine-similarity threshold (`0.25`) to refuse unrelated queries instead of hallucinating.
- **Structured Lead Extraction (Human-in-the-Loop):** Extracts lead details with **Pydantic** validation and displays a confirmation card before committing—preventing accidental or premature bookings.
- **Live Eval Metrics:** Surfaces retrieval similarity scores and guardrail decisions directly in the UI for transparent debugging.
- **Serverless-Ready:** Deployed as a Python serverless function on Vercel with a Tailwind CSS frontend.

## Tech Stack

- **Backend:** Python, FastAPI, Pydantic, NumPy
- **LLM & Embeddings:** OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`)
- **Frontend:** HTML, Tailwind CSS, Vanilla JS
- **Deployment:** Vercel (`@vercel/python` + `@vercel/static`)

## Project Structure

```text
dione-mini-cotron/
├── api/
│   └── index.py        # FastAPI app, RAG pipeline, guardrails & lead extraction
├── public/
│   └── index.html      # Tailwind CSS chat UI & confirmation card
├── requirements.txt    # Python dependencies
├── vercel.json         # Serverless routing config
└── .env                # Local environment variables (gitignored)
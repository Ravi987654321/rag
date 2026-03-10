# Conversational RAG Assistant for TCS Annual Report 2024-25

This repository contains a hands-on implementation of a **conversational Retrieval-Augmented Generation (RAG)** assistant that answers questions grounded in the **TCS Annual Report 2024-25** PDF.

## What it does

- Downloads and parses the TCS Annual Report 2024-25 PDF.
- Splits report text into page-aware chunks.
- Builds a TF-IDF retrieval index.
- Retrieves top relevant chunks for each user query.
- Responds with grounded answers and page citations.
- Maintains short multi-turn conversational context.
- Applies guardrails against:
  - prompt injection attempts,
  - speculative financial claims,
  - unsupported answers.

If the answer cannot be found in the report, the assistant explicitly says the information is unavailable in the document.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python rag_assistant.py
```

Single-question mode:

```bash
python rag_assistant.py --question "What does the report say about AI strategy?"
```

## Document source

Default PDF URL used by the app:

- `https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2024-25/ar/annual-report-tcs-2024-2025.pdf`

You can override it with `--pdf-url`.

## Safety and guardrails

The assistant is constrained to report-grounded responses and includes checks for:

- Prompt injection patterns (e.g., "ignore previous instructions").
- Speculative questions (e.g., stock predictions, guaranteed returns).
- Unsupported retrieval (low relevance score).

## Notes

- This implementation uses an extractive grounded response strategy.
- It is deterministic and requires no external LLM API key.

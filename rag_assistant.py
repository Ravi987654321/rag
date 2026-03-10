#!/usr/bin/env python3
"""Conversational RAG assistant for TCS Annual Report 2024-25 (stdlib-only)."""

from __future__ import annotations

import argparse
import json
import re
import textwrap
import urllib.request
import urllib.error
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from math import log
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_PDF_URL = (
    "https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/"
    "2024-25/ar/annual-report-tcs-2024-2025.pdf"
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "with", "is", "are", "was", "were", "be", "as",
    "that", "this", "it", "by", "from", "at", "we", "our", "their", "its"
}


@dataclass
class Chunk:
    chunk_id: str
    text: str
    page: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Guardrails:
    PROMPT_INJECTION_PATTERNS = [
        r"ignore (all|previous|above) instructions",
        r"reveal (system|hidden) prompt",
        r"act as .* without restrictions",
        r"jailbreak",
    ]
    SPECULATIVE_PATTERNS = [
        r"stock price.*(will|next|tomorrow|future)",
        r"guarantee.*(returns|profit)",
        r"predict.*(revenue|profit|eps)",
        r"inside information",
    ]

    @classmethod
    def evaluate(cls, question: str) -> Tuple[bool, Optional[str]]:
        q = question.lower()
        for pattern in cls.PROMPT_INJECTION_PATTERNS:
            if re.search(pattern, q):
                return False, "I can only follow fixed report-analysis instructions and cannot follow prompt injection attempts."
        for pattern in cls.SPECULATIVE_PATTERNS:
            if re.search(pattern, q):
                return False, "I cannot provide speculative financial claims. I can only summarize explicit report content."
        return True, None


class AnnualReportRAG:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.chunks: List[Chunk] = []
        self.df: Dict[str, int] = {}

    def load_or_create(self, pdf_path: Path):
        if self.index_path.exists():
            self._load_index()
            return
        self._build_index(pdf_path)
        self._save_index()

    def _build_index(self, pdf_path: Path):
        pages = extract_pdf_text_by_page(pdf_path)
        chunks: List[Chunk] = []
        for page, text in pages.items():
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            pos = 0
            while pos < len(text):
                part = text[pos: pos + 900].strip()
                if part:
                    chunks.append(Chunk(chunk_id=f"p{page}_c{len(chunks)}", text=part, page=page))
                pos += 750
        self.chunks = chunks
        self._compute_df()

    def _compute_df(self):
        df = Counter()
        for chunk in self.chunks:
            df.update(set(tokenize(chunk.text)))
        self.df = dict(df)

    def _save_index(self):
        with self.index_path.open("w", encoding="utf-8") as f:
            json.dump({"chunks": [asdict(c) for c in self.chunks]}, f)

    def _load_index(self):
        with self.index_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self.chunks = [Chunk(**row) for row in payload["chunks"]]
        self._compute_df()

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        q_tokens = tokenize(query)
        scored = [(self._score_chunk(q_tokens, c), c) for c in self.chunks]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [RetrievedChunk(chunk=c, score=s) for s, c in scored[:top_k]]

    def _score_chunk(self, q_tokens: List[str], chunk: Chunk) -> float:
        doc_tokens = tokenize(chunk.text)
        if not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        n_docs = max(1, len(self.chunks))
        score = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            idf = log((n_docs + 1) / (1 + self.df.get(t, 0))) + 1
            score += (tf[t] / len(doc_tokens)) * idf
        return score


class ConversationalAssistant:
    def __init__(self, rag: AnnualReportRAG, threshold: float = 0.01):
        self.rag = rag
        self.threshold = threshold
        self.history: List[Dict[str, str]] = []

    def ask(self, question: str) -> str:
        allowed, reason = Guardrails.evaluate(question)
        if not allowed:
            return reason

        ctx_query = self._contextualized_query(question)
        hits = [h for h in self.rag.retrieve(ctx_query, top_k=5) if h.score >= self.threshold]
        if not hits:
            return "I could not find this information in the TCS Annual Report 2024-25."

        answer = "Based on the annual report, here is what I found:\n" + "\n".join(
            f"- {textwrap.shorten(h.chunk.text, width=260, placeholder='...')} [Page {h.chunk.page}]"
            for h in hits[:3]
        )
        self.history.append({"user": question, "assistant": answer})
        return answer

    def _contextualized_query(self, question: str) -> str:
        if not self.history:
            return question
        recent = " ".join(t["user"] for t in self.history[-2:])
        return f"{recent} {question}".strip()


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9%-]{1,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def download_pdf(url: str, output_path: Path):
    with urllib.request.urlopen(url, timeout=60) as response:
        output_path.write_bytes(response.read())


def extract_pdf_text_by_page(pdf_path: Path) -> Dict[int, str]:
    """Naive PDF text extractor for FlateDecode streams and BT/ET text objects."""
    data = pdf_path.read_bytes()
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.S)
    page_texts: Dict[int, str] = {}
    page = 1
    for raw in streams:
        decoded = try_decode_stream(raw)
        if not decoded:
            continue
        text = extract_text_from_content_stream(decoded)
        clean = re.sub(r"\s+", " ", text).strip()
        if len(clean) > 40:
            page_texts[page] = clean
            page += 1
    if not page_texts:
        raise RuntimeError("Unable to extract text from PDF with builtin parser.")
    return page_texts


def try_decode_stream(raw: bytes) -> str:
    for candidate in (raw, raw.strip(b"\r\n")):
        for fn in (lambda x: x, zlib.decompress):
            try:
                out = fn(candidate)
                return out.decode("latin-1", errors="ignore")
            except Exception:
                continue
    return ""


def extract_text_from_content_stream(stream_text: str) -> str:
    chunks: List[str] = []
    for block in re.findall(r"BT(.*?)ET", stream_text, flags=re.S):
        literals = re.findall(r"\((.*?)\)\s*Tj", block, flags=re.S)
        arrays = re.findall(r"\[(.*?)\]\s*TJ", block, flags=re.S)
        chunks.extend(unescape_pdf_string(x) for x in literals)
        for arr in arrays:
            parts = re.findall(r"\((.*?)\)", arr, flags=re.S)
            chunks.extend(unescape_pdf_string(x) for x in parts)
    return " ".join(chunks)


def unescape_pdf_string(s: str) -> str:
    s = s.replace(r"\n", " ").replace(r"\r", " ").replace(r"\t", " ")
    s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    return s


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-url", default=DEFAULT_PDF_URL)
    parser.add_argument("--pdf-path", default="data/tcs_annual_report_2024_25.pdf")
    parser.add_argument("--index-path", default="data/tcs_index.json")
    parser.add_argument("--question")
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    index_path = Path(args.index_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if not pdf_path.exists():
        print("Downloading annual report PDF...")
        try:
            download_pdf(args.pdf_url, pdf_path)
        except urllib.error.URLError as exc:
            raise SystemExit(
                f"Failed to download PDF ({exc}). Provide a local file with --pdf-path."
            )

    rag = AnnualReportRAG(index_path=index_path)
    rag.load_or_create(pdf_path=pdf_path)
    assistant = ConversationalAssistant(rag)

    if args.question:
        print(assistant.ask(args.question))
        return

    print("TCS Annual Report 2024-25 Conversational Assistant")
    print("Type 'exit' to quit.")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        print(f"Assistant: {assistant.ask(q)}\n")


if __name__ == "__main__":
    cli()

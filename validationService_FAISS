import os
import json
from pathlib import Path

import numpy as np
import faiss as fs
from sentence_transformers import SentenceTransformer

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Any, Dict

class FaissService:
    def __init__(
        self,
        jsonl_path: str | Path,
        text_key: str = "text",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):

        self.jsonl_path = Path(jsonl_path)
        self.text_key = text_key
        self.model = SentenceTransformer(model_name)
        self.items, self.texts = self.load_sentences(self.jsonl_path, self.text_key)
        self.index, self.vector = self.build_index(self.texts)


    def load_sentences(self, jsonl_path: Path, text_key: str = "text"):
        items, texts = [], []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[Warning] Line {ln} not a valid jsonl: {e}")
                    continue

                if not data or text_key not in data or not data[text_key]:
                    print(f"[Warning] Line {ln} missing '{text_key}'")
                    continue

                items.append(data)
                texts.append(data[text_key])
        print(f"[FaissService] Loaded {len(texts)} items from {jsonl_path}")
        return items, texts

    def build_index(self, texts: list[str]):
        vector = self.model.encode(texts, normalize_embeddings=True).astype("float32")
        vector = np.ascontiguousarray(vector, dtype="float32")

        index = fs.IndexFlatIP(vector.shape[1])
        index.add(vector)
        print(f"[FaissService] Built index with {vector.shape[0]} vectors")
        return index, vector

    def search_semantic(self, query: str, k: int = 5) -> list[dict]:
        if not query:
            raise ValueError("Query is empty")

        query_vec = (
            self.model.encode([query], normalize_embeddings=True)
            .astype("float32")
        )
        query_vec = np.ascontiguousarray(query_vec, dtype="float32")

        scores, ids = self.index.search(query_vec, k)

        results: list[dict] = []
        for idx, score in zip(ids[0], scores[0]):
            i = int(idx)
            if i < 0 or i >= len(self.texts):
                continue
            text = self.texts[i]
            item = self.items[i]
            results.append(
                {
                    "id": i,
                    "text": text,
                    "score": float(score),
                }
            )
        results.sort(key=lambda x: x["score"], reverse=True)
        return results
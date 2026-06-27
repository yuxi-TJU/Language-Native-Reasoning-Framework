from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Protocol

import numpy as np

from .arrange import RID, align_article_matches
from .bm25 import BM25Common


@dataclass
class Document:
    doc_id: str
    title: str
    modules: Dict[str, str]
    metadata: Dict[str, str] = field(default_factory=dict)
    parameters: Dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(self.modules.values())


@dataclass
class RetrievalHit:
    doc_id: str
    score: float
    source: str
    module: str = "document"


class SemanticIndex(Protocol):
    def search(self, query: str, top_k: int) -> List[RetrievalHit]:
        ...


class InMemorySemanticIndex:
    """Minimal semantic-index implementation using token overlap.

    Replace this with a vector database or embedding backend for production use.
    """

    def __init__(self, documents: List[Document]):
        self.documents = documents

    def search(self, query: str, top_k: int) -> List[RetrievalHit]:
        query_terms = set(query.lower().split())
        hits = []
        for doc in self.documents:
            terms = set(doc.text.lower().split())
            score = len(query_terms & terms) / max(len(query_terms), 1)
            hits.append(RetrievalHit(doc.doc_id, score, "semantic"))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]


class HybridRAGPipeline:
    def __init__(self, documents: List[Document], semantic_index: SemanticIndex | None = None):
        if not documents:
            raise ValueError("HybridRAGPipeline requires at least one document")
        self.documents = {doc.doc_id: doc for doc in documents}
        self.doc_list = documents
        self.semantic_index = semantic_index or InMemorySemanticIndex(documents)
        self.bm25 = BM25Common([doc.text for doc in documents])

    def retrieve(
        self,
        query: str,
        keyvalues: List[Dict[str, str]] | None = None,
        top_k: int = 5,
        fuzzy_bm25: bool = True,
    ) -> List[Dict]:
        keyvalues = keyvalues or []
        matches = []

        matches.extend(self._parameter_matches(keyvalues))
        matches.extend(self._bm25_matches(query, top_k=top_k, fuzzy=fuzzy_bm25))
        matches.extend(self._semantic_matches(query, top_k=top_k))

        ranked = align_article_matches(matches, kv_counts=len(keyvalues))
        for row in ranked:
            doc = self.documents[row["article_id"]]
            row["title"] = doc.title
            row["metadata"] = doc.metadata
        return ranked[:top_k]

    def _parameter_matches(self, keyvalues: List[Dict[str, str]]) -> List[Dict]:
        matches = []
        for doc in self.doc_list:
            flags = []
            for kv in keyvalues:
                keyword = str(kv.get("keyword", "")).lower()
                value = str(kv.get("value", "")).lower()
                haystack = " ".join([doc.text, " ".join(doc.parameters.values())]).lower()
                flags.append(bool(keyword and keyword in haystack and (not value or value in haystack)))
            if any(flags):
                score = sum(flags) / len(flags)
                matches.append({
                    "rid": RID(doc.doc_id, "parameters"),
                    "match_score": score,
                    "matches": flags,
                })
        return matches

    def _bm25_matches(self, query: str, top_k: int, fuzzy: bool) -> List[Dict]:
        tokens = query.split()
        scores = self.bm25.fuzzy_get_scores(tokens) if fuzzy else self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        matches = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            doc = self.doc_list[int(idx)]
            matches.append({"rid": RID(doc.doc_id, "document"), "bm_score": score})
        return matches

    def _semantic_matches(self, query: str, top_k: int) -> List[Dict]:
        matches = []
        for hit in self.semantic_index.search(query, top_k):
            if hit.score <= 0:
                continue
            matches.append({"rid": RID(hit.doc_id, hit.module), "score": hit.score})
        return matches

    def format_context(self, ranked_results: Iterable[Dict]) -> str:
        sections = []
        for index, result in enumerate(ranked_results, 1):
            doc = self.documents[result["article_id"]]
            body = "\n\n".join(f"## {name}\n{content}" for name, content in doc.modules.items())
            sections.append(f"# <{index}> {doc.title}\n{body}")
        return "\n\n".join(sections)

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

from .scores import sigmoid, sigmoid_max_score


@dataclass(frozen=True)
class RID:
    """Record identifier for a module or chunk in a structured document."""

    article_id: str
    module: str
    chunk_id: Optional[str] = None


def align_rid_matches(matches: List[Dict], return_dict: bool = False):
    rid_matches = defaultdict(dict)

    for row in matches:
        rid = row["rid"]
        data = rid_matches[rid]
        data.setdefault("rid", rid)
        data.setdefault("kv_score", 0.0)
        data.setdefault("sm_score", 0.0)
        data.setdefault("bm_score", 0.0)

        if row.get("match_score") is not None:
            matches_flags = row.get("matches") or []
            data["kv_score"] = sum(matches_flags) / len(matches_flags) if matches_flags else row["match_score"]
        if row.get("score") is not None:
            data["sm_score"] = sigmoid(row["score"])
        if row.get("bm_score") is not None:
            data["bm_score"] = sigmoid(row["bm_score"], k=0.25)

    for data in rid_matches.values():
        data["overall_score"] = (
            0.25 * data["kv_score"] + 0.35 * data["bm_score"] + 0.40 * data["sm_score"]
        )

    if return_dict:
        return rid_matches
    return sorted(rid_matches.values(), key=lambda x: x["overall_score"], reverse=True)


def align_article_matches(matches: List[Dict], kv_counts: int) -> List[Dict]:
    rid_matches = align_rid_matches(matches, return_dict=True)
    article_matches = defaultdict(dict)

    for row in matches:
        rid = row["rid"]
        data = article_matches[rid.article_id]
        data.setdefault("article_id", rid.article_id)
        data.setdefault("rids", [])
        data.setdefault("kv_matches", [False] * kv_counts)
        data.setdefault("kv_scores", [])
        data.setdefault("sm_scores", [])
        data.setdefault("bm_scores", [])

        data["rids"].append(rid)
        if row.get("match_score") is not None:
            data["kv_scores"].append(row["match_score"])
            for i, flag in enumerate(row.get("matches", [])):
                if i < len(data["kv_matches"]) and flag:
                    data["kv_matches"][i] = True
        if row.get("score") is not None:
            data["sm_scores"].append(row["score"])
        if row.get("bm_score") is not None:
            data["bm_scores"].append(row["bm_score"])

    for data in article_matches.values():
        data["kv_score"] = sum(data["kv_matches"]) / kv_counts if kv_counts else 0.0
        data["sm_score"] = sigmoid_max_score(data["sm_scores"])
        data["bm_score"] = sigmoid_max_score(data["bm_scores"], k=0.25)
        data["overall_score"] = 0.25 * data["kv_score"] + 0.35 * data["bm_score"] + 0.40 * data["sm_score"]

        all_matches = [rid_matches[rid] for rid in data["rids"]]
        important = sorted(all_matches, key=lambda x: x["overall_score"], reverse=True)[:10]
        data["important_rids"] = [item["rid"] for item in important]

    return sorted(article_matches.values(), key=lambda x: x["overall_score"], reverse=True)


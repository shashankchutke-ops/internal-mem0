"""Recency-prioritized search reranking and learn/unlearn reconciliation helpers."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _memory_timestamp(item: Dict[str, Any]) -> Optional[datetime]:
    return _parse_timestamp(item.get("updated_at")) or _parse_timestamp(item.get("created_at"))


def apply_recency_rerank(
    results: List[Dict[str, Any]],
    *,
    now: Optional[datetime] = None,
    recency_weight: float = 0.20,
    half_life_days: float = 30.0,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Prioritize newer memories over older ones via multiplicative half-life decay.

    adjusted_score = semantic_score * (1 - w + w * 0.5 ** (age_days / half_life_days))
    """
    if not results:
        return []

    reference_now = now or datetime.now(timezone.utc)
    weight = max(0.0, min(1.0, float(recency_weight)))

    enriched: List[tuple[float, float, Dict[str, Any]]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        semantic_score = float(copy.get("score") or 0.0)
        ts = _memory_timestamp(copy)
        ts_epoch = ts.timestamp() if ts is not None else 0.0

        if weight > 0.0 and half_life_days > 0.0:
            if ts is not None:
                age_days = max(0.0, (reference_now - ts).total_seconds() / 86400.0)
                recency_factor = 0.5 ** (age_days / half_life_days)
            else:
                recency_factor = 0.5
            adjusted = semantic_score * (1.0 - weight + weight * recency_factor)
            copy["semantic_score"] = semantic_score
            copy["recency_factor"] = round(recency_factor, 4)
            copy["score"] = adjusted
        else:
            adjusted = semantic_score

        enriched.append((adjusted, ts_epoch, copy))

    enriched.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    ordered = [entry[2] for entry in enriched]
    if top_k is not None:
        return ordered[:top_k]
    return ordered


def _extract_json_object(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1].removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _format_candidates(candidates: Iterable[Dict[str, Any]]) -> str:
    lines = []
    for item in candidates:
        mid = str(item.get("id") or "")
        text = str(item.get("memory") or "").strip()
        ts = str(item.get("updated_at") or item.get("created_at") or "unknown")[:10]
        if mid and text:
            lines.append(f"- id={mid} (date={ts}): {text}")
    return "\n".join(lines)


def select_superseded_ids(
    llm: Any,
    new_fact: str,
    candidates: List[Dict[str, Any]],
    *,
    fallback_threshold: float = 0.88,
) -> List[str]:
    """Return candidate IDs contradicted, outdated, or duplicated by new_fact."""
    valid_ids = {str(c["id"]) for c in candidates if isinstance(c, dict) and c.get("id")}
    if not valid_ids:
        return []

    formatted = _format_candidates(candidates)
    prompt = (
        "You maintain an AI agent's long-term memory so it never hallucinates stale facts.\n"
        "A NEW verified learning is being stored. Below are EXISTING memories that matched semantically.\n"
        "Return the IDs of existing memories that are CONTRADICTED, OUTDATED/SUPERSEDED, or "
        "SUBSTANTIALLY DUPLICATED by the new learning and must be deleted.\n"
        "Do NOT delete an existing memory if it is about a different subject, account, file, or "
        "distinct fact that remains true alongside the new learning.\n\n"
        f"NEW LEARNING:\n{new_fact}\n\n"
        f"EXISTING MEMORIES:\n{formatted}\n\n"
        'Respond with STRICT JSON only: {"supersede_ids": ["id1", ...]}'
    )
    try:
        raw = llm.generate_response([{"role": "user", "content": prompt}])
        parsed = _extract_json_object(raw)
        if parsed is not None and isinstance(parsed.get("supersede_ids"), list):
            return [str(mid) for mid in parsed["supersede_ids"] if str(mid) in valid_ids]
    except Exception:
        logger.warning("LLM reconciliation failed in /learn; falling back to high-similarity dedup", exc_info=True)

    # shortcut: if the LLM call fails, only supersede near-identical duplicates (>= 0.88)
    # so we never accidentally delete distinct memories; upgrade if local/offline models are added.
    return [
        str(c["id"])
        for c in candidates
        if isinstance(c, dict) and c.get("id") and float(c.get("score") or 0.0) >= fallback_threshold
    ]


def select_unlearn_ids(
    llm: Any,
    claim_to_unlearn: str,
    candidates: List[Dict[str, Any]],
) -> List[str]:
    """Return candidate IDs that assert, depend on, or match the false/stale claim to unlearn."""
    valid_ids = {str(c["id"]) for c in candidates if isinstance(c, dict) and c.get("id")}
    if not valid_ids:
        return []

    formatted = _format_candidates(candidates)
    prompt = (
        "You maintain an AI agent's long-term memory so it never hallucinates stale facts.\n"
        "The user or agent asked to UNLEARN (forget) the claim/topic described below.\n"
        "Select ONLY the existing memory IDs that assert, repeat, or depend on the stale/wrong "
        "claim or topic to be forgotten.\n"
        "Do NOT select memories that state a DIFFERENT or CORRECTED truth (for example, if asked "
        "to unlearn 'server IP is 1.2.3.4', do NOT delete a memory saying 'server IP is 5.6.7.8').\n\n"
        f"CLAIM / TOPIC TO UNLEARN:\n{claim_to_unlearn}\n\n"
        f"CANDIDATE MEMORIES:\n{formatted}\n\n"
        'Respond with STRICT JSON only: {"unlearn_ids": ["id1", ...]}'
    )
    try:
        raw = llm.generate_response([{"role": "user", "content": prompt}])
        parsed = _extract_json_object(raw)
        if parsed is not None and isinstance(parsed.get("unlearn_ids"), list):
            return [str(mid) for mid in parsed["unlearn_ids"] if str(mid) in valid_ids]
    except Exception:
        logger.warning("LLM filter failed in /unlearn; returning no automatic deletions", exc_info=True)
    return []

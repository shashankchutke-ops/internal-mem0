"""Self-hosted extension router: recency-prioritized search, /learn, and /unlearn.

Kept isolated from upstream server/main.py so future syncs from mem0ai/mem0
only need a router include and one hook call in /search.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from auth import verify_auth
from errors import upstream_error
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from mem0.exceptions import ValidationError as Mem0ValidationError
from pydantic import BaseModel, Field
from server_state import get_memory_instance

logger = logging.getLogger(__name__)
router = APIRouter(tags=["learning"])

DEFAULT_RECENCY_WEIGHT = float(os.environ.get("MEM0_RECENCY_WEIGHT", "0.20"))
DEFAULT_RECENCY_HALF_LIFE_DAYS = float(os.environ.get("MEM0_RECENCY_HALF_LIFE_DAYS", "30.0"))


class LearnRequest(BaseModel):
    content: str = Field(..., min_length=1, description="Verified fact or learning to store.")
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    expiration_date: Optional[str] = Field(None, description="Expiration date in YYYY-MM-DD format.")
    supersede_ids: Optional[List[str]] = Field(
        None, description="Explicit existing memory IDs to delete and replace with this learning."
    )
    reconcile: bool = Field(
        True,
        description="Automatically find and delete contradicting, outdated, or duplicate memories.",
    )
    reconcile_threshold: float = Field(0.68, ge=0.0, le=1.0)
    reconcile_top_k: int = Field(8, ge=1, le=25)


class UnlearnRequest(BaseModel):
    query: Optional[str] = Field(None, description="Stale or incorrect claim/topic to forget.")
    memory_ids: Optional[List[str]] = Field(None, description="Explicit memory IDs to delete.")
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    run_id: Optional[str] = None
    reason: Optional[str] = Field(None, description="Why this memory is being unlearned (logged).")
    threshold: float = Field(0.62, ge=0.0, le=1.0)
    top_k: int = Field(10, ge=1, le=50)
    llm_filter: bool = Field(
        True,
        description="Use the LLM to confirm candidates actually match the false/stale claim before deleting.",
    )
    dry_run: bool = Field(False, description="Preview matched memories without deleting.")


def _client_error(exc: Exception) -> HTTPException:
    detail = str(exc)
    status_code = 404 if isinstance(exc, ValueError) and "not found" in detail.lower() else 400
    return HTTPException(status_code=status_code, detail=detail)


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
    recency_weight: float = DEFAULT_RECENCY_WEIGHT,
    half_life_days: float = DEFAULT_RECENCY_HALF_LIFE_DAYS,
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


def search_with_recency(
    memory_instance: Any,
    *,
    query: str,
    filters: Dict[str, Any],
    params: Dict[str, Any],
    requested_top_k: Optional[int],
    recency_weight: Optional[float] = None,
    half_life_days: Optional[float] = None,
) -> Any:
    """Run vector search and apply multiplicative recency reranking when enabled."""
    weight = DEFAULT_RECENCY_WEIGHT if recency_weight is None else recency_weight
    half_life = DEFAULT_RECENCY_HALF_LIFE_DAYS if half_life_days is None else half_life_days

    search_params = dict(params)
    if weight > 0.0:
        base_k = requested_top_k if requested_top_k is not None else 10
        search_params["top_k"] = min(max(base_k * 3, 25), 100)
    elif requested_top_k is not None:
        search_params["top_k"] = requested_top_k

    raw = memory_instance.search(query=query, filters=filters, **search_params)
    if weight <= 0.0:
        return raw

    if isinstance(raw, dict) and isinstance(raw.get("results"), list):
        reranked = dict(raw)
        reranked["results"] = apply_recency_rerank(
            raw["results"],
            recency_weight=weight,
            half_life_days=half_life,
            top_k=requested_top_k,
        )
        return reranked
    if isinstance(raw, list):
        return apply_recency_rerank(
            raw,
            recency_weight=weight,
            half_life_days=half_life,
            top_k=requested_top_k,
        )
    return raw


def _extract_results(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, dict) and isinstance(raw.get("results"), list):
        return [r for r in raw["results"] if isinstance(r, dict)]
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    return []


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


@router.post("/learn", summary="Learn a new fact and supersede stale/contradicting memories")
def learn_memory(req: LearnRequest, _auth=Depends(verify_auth)):
    """Store a verified learning while deleting stale, contradicting, or duplicate memories."""
    content = req.content.strip()
    if not content:
        raise HTTPException(status_code=400, detail="content must not be empty.")
    if not any([req.user_id, req.agent_id, req.run_id]):
        raise HTTPException(status_code=400, detail="At least one identifier (user_id, agent_id, run_id) is required.")

    try:
        mem = get_memory_instance()
        to_delete: List[str] = []
        seen_ids: set[str] = set()

        for mid in req.supersede_ids or []:
            mid_clean = str(mid).strip()
            if mid_clean and mid_clean not in seen_ids:
                seen_ids.add(mid_clean)
                to_delete.append(mid_clean)

        if req.reconcile:
            scope_filters: Dict[str, Any] = {}
            if req.user_id:
                scope_filters["user_id"] = req.user_id
            elif req.agent_id:
                scope_filters["agent_id"] = req.agent_id
            elif req.run_id:
                scope_filters["run_id"] = req.run_id

            raw_hits = mem.search(query=content[:2000], filters=scope_filters, top_k=req.reconcile_top_k)
            candidates = [
                h
                for h in _extract_results(raw_hits)
                if h.get("id") and float(h.get("score") or 0.0) >= req.reconcile_threshold
            ]
            for mid in select_superseded_ids(mem.llm, content, candidates):
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    to_delete.append(mid)

        superseded_ids: List[str] = []
        for mid in to_delete:
            try:
                mem.delete(memory_id=mid)
                superseded_ids.append(mid)
            except (ValueError, Mem0ValidationError):
                logger.info("Skipping supersede delete for missing memory_id=%s", mid)

        metadata = dict(req.metadata or {})
        metadata["learned_at"] = datetime.now(timezone.utc).isoformat()
        if superseded_ids:
            metadata["superseded_ids"] = superseded_ids

        add_params: Dict[str, Any] = {
            "messages": [{"role": "user", "content": content}],
            "infer": False,
            "metadata": metadata,
        }
        if req.user_id:
            add_params["user_id"] = req.user_id
        if req.agent_id:
            add_params["agent_id"] = req.agent_id
        if req.run_id:
            add_params["run_id"] = req.run_id
        if req.expiration_date is not None:
            add_params["expiration_date"] = req.expiration_date

        learned = mem.add(**add_params)
        return JSONResponse(
            content={
                "learned": learned,
                "superseded_ids": superseded_ids,
                "superseded_count": len(superseded_ids),
            }
        )
    except (ValueError, Mem0ValidationError) as e:
        raise _client_error(e)
    except HTTPException:
        raise
    except Exception:
        raise upstream_error()


@router.post("/unlearn", summary="Unlearn (forget) stale, wrong, or hallucinated memories")
def unlearn_memory(req: UnlearnRequest, _auth=Depends(verify_auth)):
    """Delete memories by explicit IDs and/or semantic match against a false/stale claim."""
    query = (req.query or "").strip()
    explicit_ids = [str(mid).strip() for mid in (req.memory_ids or []) if str(mid).strip()]
    if not query and not explicit_ids:
        raise HTTPException(status_code=400, detail="Provide at least one of query or memory_ids.")
    if query and not any([req.user_id, req.agent_id, req.run_id]):
        raise HTTPException(
            status_code=400,
            detail="At least one identifier (user_id, agent_id, run_id) is required when unlearning by query.",
        )

    try:
        mem = get_memory_instance()
        target_ids: List[str] = []
        seen_ids: set[str] = set()
        matches: List[Dict[str, Any]] = []

        for mid in explicit_ids:
            if mid not in seen_ids:
                seen_ids.add(mid)
                target_ids.append(mid)

        if query:
            scope_filters = {
                k: v for k, v in {"user_id": req.user_id, "agent_id": req.agent_id, "run_id": req.run_id}.items() if v
            }
            raw_hits = mem.search(query=query[:2000], filters=scope_filters, top_k=req.top_k)
            candidates = [
                h
                for h in _extract_results(raw_hits)
                if h.get("id") and float(h.get("score") or 0.0) >= req.threshold
            ]
            selected_ids = (
                select_unlearn_ids(mem.llm, query, candidates)
                if req.llm_filter and candidates
                else [str(c["id"]) for c in candidates]
            )
            selected_set = set(selected_ids)
            for item in candidates:
                mid = str(item["id"])
                if mid in selected_set:
                    matches.append(
                        {
                            "id": mid,
                            "memory": item.get("memory"),
                            "score": item.get("score"),
                            "updated_at": item.get("updated_at") or item.get("created_at"),
                        }
                    )
                    if mid not in seen_ids:
                        seen_ids.add(mid)
                        target_ids.append(mid)

        if req.dry_run:
            return JSONResponse(
                content={
                    "unlearned_ids": [],
                    "unlearned_count": 0,
                    "candidate_ids": target_ids,
                    "matches": matches,
                    "dry_run": True,
                }
            )

        deleted_ids: List[str] = []
        for mid in target_ids:
            try:
                mem.delete(memory_id=mid)
                deleted_ids.append(mid)
            except (ValueError, Mem0ValidationError):
                logger.info("Skipping unlearn delete for missing memory_id=%s", mid)

        if deleted_ids:
            logger.info(
                "Unlearned %d memory(ies) (reason=%r): %s",
                len(deleted_ids),
                req.reason,
                ", ".join(deleted_ids),
            )

        return JSONResponse(
            content={
                "unlearned_ids": deleted_ids,
                "unlearned_count": len(deleted_ids),
                "matches": matches,
                "dry_run": False,
            }
        )
    except (ValueError, Mem0ValidationError) as e:
        raise _client_error(e)
    except HTTPException:
        raise
    except Exception:
        raise upstream_error()

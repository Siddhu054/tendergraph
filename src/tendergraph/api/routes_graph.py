"""Graph exploration."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from tendergraph.api.deps import ApiState, get_state

router = APIRouter(prefix="/graph", tags=["graph"])
State = Annotated[ApiState, Depends(get_state)]
MAX_UI_NODES = 400


@router.get("/subgraph")
def subgraph(
    st: State,
    node_ids: Annotated[str, Query(max_length=8000, description="comma separated node ids")],
    depth: Annotated[int, Query(ge=0, le=3)] = 1,
) -> dict:
    store = st.app.graph_or_none()
    if store is None:
        raise HTTPException(503, "The graph store is unavailable.")
    ids = [i for i in node_ids.split(",") if i][:100]
    data = store.export_subgraph(ids, depth)
    if len(data["nodes"]) > MAX_UI_NODES:
        first = set(ids)
        kept = sorted(data["nodes"], key=lambda n: n["id"] not in first)[:MAX_UI_NODES]
        ok = {n["id"] for n in kept}
        links = [e for e in data["links"] if e["source"] in ok and e["target"] in ok]
        return {"nodes": kept, "links": links, "truncated": True}
    return {**data, "truncated": False}


@router.get("/stats")
def stats(st: State) -> dict:
    store = st.app.graph_or_none()
    if store is None:
        raise HTTPException(503, "The graph store is unavailable.")
    return store.stats()

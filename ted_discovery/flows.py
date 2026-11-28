"""State transitions for recommendations: new query, More Like This, Back, Show More. Callback-safe (no navigation here)."""
from __future__ import annotations

import streamlit as st

import config
import recommend as R

STEP = 6
MAX_K = 30


def _store():
    import data_access as da
    return da.get_store()


def new_query(spec: R.QuerySpec) -> None:
    st.session_state["spec"] = spec
    st.session_state["result"] = R.safe_recommend(_store(), spec)
    st.session_state["history"] = []
    st.session_state["ctx"] = {"kind": "query"}
    st.session_state["scroll_top"] = st.session_state.get("scroll_top", 0) + 1


def more_like(talk_id: int) -> None:
    """Recommendations contextual to ONE clicked talk. The previous results are kept so Back can restore them."""
    prev_spec, prev_res = st.session_state.get("spec"), st.session_state.get("result")
    hist = list(st.session_state.get("history") or [])
    if prev_res is not None:
        hist.append({"spec": prev_spec, "result": prev_res, "ctx": st.session_state.get("ctx") or {"kind": "query"}})
    spec = R.QuerySpec(liked_ids=[int(talk_id)], k=STEP, approach=config.DEFAULT_APPROACH)
    st.session_state["history"] = hist[-8:]
    st.session_state["spec"] = spec
    st.session_state["result"] = R.safe_recommend(_store(), spec)
    st.session_state["ctx"] = {"kind": "similar", "source": int(talk_id)}
    st.session_state["scroll_top"] = st.session_state.get("scroll_top", 0) + 1


def go_back() -> None:
    hist = list(st.session_state.get("history") or [])
    if not hist:
        return
    h = hist.pop()
    st.session_state.update({"spec": h["spec"], "result": h["result"], "ctx": h["ctx"], "history": hist})
    st.session_state["scroll_top"] = st.session_state.get("scroll_top", 0) + 1


def show_more() -> None:
    spec = st.session_state.get("spec")
    if spec is None:
        return
    spec.k = min(spec.k + STEP, MAX_K)
    st.session_state["spec"] = spec
    st.session_state["result"] = R.safe_recommend(_store(), spec)   # no scroll change: the reader stays where they are


def surprise() -> None:
    """Surprise Me: start from a random well-formed talk (has a transcript and is not an outlier in views),
    then show its nearest neighbours with the normal engine. Randomness only picks the starting talk."""
    import random
    store = _store()
    df = store.df
    ok = [i for i in range(len(df)) if store.has_t[i]]
    floor = float(df["views"].median())
    pool = [i for i in ok if df.iloc[i]["views"] >= floor] or ok or list(range(len(df)))
    tid = int(df.iloc[random.choice(pool)]["talk_id"])
    more_like(tid)
    st.session_state["ctx"] = {"kind": "similar", "source": tid, "surprise": True}

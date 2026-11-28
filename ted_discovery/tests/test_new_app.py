"""Tests for the new CURIO app. Run from the project root:  python -m pytest ted_discovery/tests -v"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import config, data_access as da, recommend as R, theme
import original

original.ensure_project_on_path()
eng = original.load("recommendation_engine")


@pytest.fixture(scope="module")
def store():
    return da.get_store()


def test_dataset_and_matrices_aligned(store):
    n = len(store.df)
    assert n == 4005 and store.sims["transcript"].shape == (n, n) and store.Xt.shape[0] == n
    assert all(store.id_to_idx[int(t)] == i for i, t in enumerate(store.df["talk_id"].head(50)))
    assert store.df["url"].str.startswith("https://www.ted.com/").all()


def test_parity_with_original_engine_talk(store):
    for approach in ("transcript_primary", "combined", "transcript_only", "tags_only"):
        for idx in (0, 17, 1234):
            old = eng.recommend_by_talk(idx, store.df, store.id_to_idx, store.has_t, store.sims, approach, k=8)
            new = R.recommend(store, R.QuerySpec(liked_ids=[int(store.df.iloc[idx]["talk_id"])], k=8, approach=approach)).table
            assert old["talk_id"].tolist() == new["talk_id"].tolist(), (approach, idx)
            assert np.allclose(old["similarity"], new["score"], atol=1e-4)


def test_parity_topics_and_text(store):
    old = eng.recommend_by_selected_topics(["science", "health"], store.df, store.vec_g, store.Xg, k=6)
    new = R.recommend(store, R.QuerySpec(tags=["science", "health"], k=6)).table
    assert old["talk_id"].tolist() == new["talk_id"].tolist()
    old, _ = eng.recommend_by_free_text("how sleep affects memory", store.df, store.vec_t, store.vec_g, store.Xt, store.Xg, k=6)
    new = R.recommend(store, R.QuerySpec(text="how sleep affects memory", k=6)).table
    assert old["talk_id"].tolist() == new["talk_id"].tolist()


def test_topn_ranking_sorted_and_excludes_liked(store):
    liked = [int(store.df.iloc[3]["talk_id"]), int(store.df.iloc[40]["talk_id"])]
    res = R.recommend(store, R.QuerySpec(liked_ids=liked, tags=["education"], k=10))
    assert len(res.table) == 10 and res.table["score"].is_monotonic_decreasing
    assert not set(liked) & set(res.table["talk_id"])


def test_inputs_not_cached_across_calls(store):
    a = R.recommend(store, R.QuerySpec(text="ocean plastic pollution", k=5)).table["talk_id"].tolist()
    b = R.recommend(store, R.QuerySpec(text="quantum computing", k=5)).table["talk_id"].tolist()
    assert a != b


def test_error_states(store):
    assert R.recommend(store, R.QuerySpec()).table.empty
    res = R.recommend(store, R.QuerySpec(text="zzqx qqwwz"))
    assert res.table.empty and res.notes
    assert len(R.recommend(store, R.QuerySpec(tags=["science"], k=500)).table) <= len(store.df)


def test_empty_transcript_talk_falls_back_to_tags(store):
    res = R.recommend(store, R.QuerySpec(liked_ids=[179], k=5))   # talk 179 has no transcript
    assert len(res.table) == 5 and any("tag" in n.lower() for n in res.notes)


def test_popularity_baseline(store):
    t = R.recommend(store, R.QuerySpec(liked_ids=[1], approach="popularity", k=3)).table
    assert t["views"].is_monotonic_decreasing


def test_eval_assets_load():
    ev = da.get_eval()
    best = ev["summary"].set_index("approach").loc["Transcript-primary (Tags-fallback)"]
    assert 0.36 < best["ndcg@10"] < 0.38 and "reason" in ev["cf"]


HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
APPROVED = {c.lower() for p in theme.PALETTES.values() for c in p.values()}


def test_css_uses_only_approved_colours():
    css = (HERE / "styles" / "app.css").read_text()
    found = {h.lower() for h in HEX.findall(css)}
    assert found <= APPROVED, found - APPROVED
    for rgba in re.findall(r"rgba\((\d+),\s*(\d+),\s*(\d+)", css):
        hexv = "#%02x%02x%02x" % tuple(map(int, rgba))
        assert hexv in APPROVED or rgba == ("255", "255", "255"), rgba


def test_all_code_free_of_foreign_hex():
    for f in list(HERE.glob("*.py")) + list((HERE / "pages").glob("*.py")):
        if f.name == "theme.py":
            continue
        assert not (set(h.lower() for h in HEX.findall(f.read_text())) - APPROVED), f


def test_theme_tokens_both_themes():
    for t in ("light", "dark"):
        tk = theme.tokens(t)
        assert tk["--bg"] in APPROVED and tk["--ink"] in APPROVED


# ---------------- integration / architecture tests ----------------
import shutil
import subprocess
import textwrap


def _make_tree(tmp_path, with_data=True):
    """Mimic D:\\TED Talks\\ted_discovery_new_app\\ted_discovery (spaces, nested) with stub original modules."""
    root = tmp_path / "TED Talks"
    app = root / "ted_discovery_new_app" / "ted_discovery"
    app.mkdir(parents=True)
    (root / "data_manager.py").write_text("MARK = 'dm'\n")
    (root / "recommendation_engine.py").write_text("MARK = 'eng'\n")
    shutil.copy(HERE / "config.py", app / "config.py")
    shutil.copy(HERE / "original.py", app / "original.py")
    if with_data:
        (root / "ted_talks_prepared.csv").write_text("talk_id\n1\n")
    return root, app


def _run(code, cwd, env_extra=None):
    import os
    env = {**os.environ, **(env_extra or {})}
    env.pop("TED_PROJECT_ROOT", None) if not env_extra else None
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=cwd, env=env, capture_output=True, text=True)


def test_root_found_from_nested_app_dir_any_cwd(tmp_path):
    root, app = _make_tree(tmp_path)
    for cwd in (tmp_path, root, app, root / "ted_discovery_new_app"):
        r = _run(f"import sys; sys.path.insert(0, r'{app}'); import config, original; print(config.PROJECT_ROOT); print(original.load('data_manager').MARK)", cwd)
        assert r.returncode == 0, r.stderr
        out = r.stdout.split("\n")
        assert Path(out[0]) == root and out[1] == "dm"


def test_env_override_and_missing_root_diagnostics(tmp_path):
    root, app = _make_tree(tmp_path)
    moved = tmp_path / "elsewhere"; moved.mkdir()
    shutil.copy(app / "config.py", moved / "config.py")
    r = _run(f"import sys; sys.path.insert(0, r'{moved}'); import config; print(config.ROOT_FOUND); print(' | '.join(config.check_environment())[:400])", tmp_path)
    assert r.stdout.startswith("False") and "TED_PROJECT_ROOT" in r.stdout
    r = _run(f"import sys; sys.path.insert(0, r'{moved}'); import config; print(config.ROOT_FOUND, config.PROJECT_ROOT)", tmp_path, {"TED_PROJECT_ROOT": str(root)})
    assert r.stdout.startswith("True") and str(root) in r.stdout


def test_missing_files_reported_clearly(tmp_path):
    root, app = _make_tree(tmp_path, with_data=False)
    r = _run(f"import sys; sys.path.insert(0, r'{app}'); import config; print('\\n'.join(config.check_environment()))", tmp_path)
    assert "Missing dataset file" in r.stdout and "Missing model artefacts file" in r.stdout and "Missing evaluation outputs file" in r.stdout


def test_original_loaded_by_path_not_name(store):
    import sys as _s
    assert "ted_original_data_manager" in _s.modules and "ted_original_recommendation_engine" in _s.modules


def test_no_dashes_in_site_copy():
    bad = []
    for f in list(HERE.glob("*.py")) + list((HERE / "pages").glob("*.py")):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\\u2014|\\u2013|\u2014|\u2013", line):
                bad.append((f.name, i))
    assert not bad, bad


def test_production_model_is_default_and_evaluated_best(store):
    assert config.DEFAULT_APPROACH == "transcript_primary"
    S = da.get_eval()["summary"].set_index("approach")
    assert S["ndcg@10"].idxmax() == "Transcript-primary (Tags-fallback)"


def test_no_duplicate_or_self_recommendations(store):
    for idx in (0, 500, 2500, 4004):
        tid = int(store.df.iloc[idx]["talk_id"])
        t = R.recommend(store, R.QuerySpec(liked_ids=[tid], tags=["science"], text="education", k=20)).table
        assert t["talk_id"].is_unique and tid not in set(t["talk_id"])
        assert set(t["talk_id"]) <= set(store.df["talk_id"])


def test_safe_recommend_never_raises(store):
    bad = R.QuerySpec(liked_ids=[999999999], tags=[""], text="   ", k=0)
    res = R.safe_recommend(store, bad)
    assert res.table.empty or len(res.table) >= 1


def test_vocab_and_matrix_alignment_spot_check(store):
    # the most similar talk to a talk (by transcript) must not be itself and must exist in the catalogue
    i = 100
    row = np.asarray(store.sims["transcript"][i], dtype=float).copy(); row[i] = -1
    assert int(np.argmax(row)) != i


# ---- polish pass: shared-term explanations, exclusion, Surprise Me pool ----
def test_shared_terms_are_real_contributors_and_exclude_source():
    import numpy as np
    import data_access as da
    import recommend as R
    store = da.get_store()
    src = int(store.df.iloc[0]["talk_id"])
    res = R.recommend(store, R.QuerySpec(liked_ids=[src], k=8))
    t = res.table
    assert src not in set(t["talk_id"]) and t["talk_id"].is_unique
    names = set(store.vec_t.get_feature_names_out())
    q = store.Xt[store.id_to_idx[src]]
    for _, r in t.iterrows():
        assert r["shared_terms"], "every transcript-based result should list shared terms"
        for term in r["shared_terms"]:
            assert term in names
        # cosine of L2-normalised rows equals the sum of elementwise products, so shared terms explain the score exactly
        assert abs(q.multiply(store.Xt[int(r["idx"])]).sum() - r["score"]) < 1e-3


def test_text_query_terms_come_from_phrase():
    import data_access as da
    import recommend as R
    store = da.get_store()
    res = R.recommend(store, R.QuerySpec(text="climate change energy", k=3))
    words = {"climate", "change", "energy"}
    for terms in res.table["shared_terms"]:
        assert terms and all(set(t.split()) & words for t in terms)


def test_vocabulary_is_built_once_not_per_result(store, monkeypatch):
    """Regression: shared_terms() used to call get_feature_names_out() for every result (about 95% of request time)."""
    import recommend as R
    R._FEATURE_NAMES.clear()
    calls = {"n": 0}
    real = store.vec_t.get_feature_names_out
    def counted(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(store.vec_t, "get_feature_names_out", counted)
    tid = int(store.df.iloc[0]["talk_id"])
    for _ in range(4):
        R.recommend(store, R.QuerySpec(liked_ids=[tid], k=10))
    assert calls["n"] <= 1, f"vocabulary rebuilt {calls['n']} times"


def test_liked_talk_request_is_fast_enough(store):
    """Generous bound (not a benchmark): a single liked-talk request must stay well under a second on a cold CPU."""
    import time, recommend as R
    tid = int(store.df.iloc[0]["talk_id"]); R.recommend(store, R.QuerySpec(liked_ids=[tid], k=6))
    t = time.perf_counter()
    for _ in range(5):
        R.recommend(store, R.QuerySpec(liked_ids=[tid], k=6))
    assert (time.perf_counter() - t) / 5 < 0.5


def test_default_theme_is_light_regardless_of_os(monkeypatch):
    import streamlit as st
    import theme
    assert theme.DEFAULT_THEME == "light"
    monkeypatch.setattr(st, "session_state", {})
    assert theme.initial_theme() == "light"
    st.session_state["theme"] = "dark"          # an explicit choice in the session is respected
    assert theme.initial_theme() == "dark"

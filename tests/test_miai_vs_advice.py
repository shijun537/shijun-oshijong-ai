"""tools/miai_vs_advice.py のテスト。mikiri も riichienv も torch も使いません（作り物の返事と作り物の牌譜）。

  python tests/test_miai_vs_advice.py
"""
import gzip
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import miai_vs_advice as mva  # noqa: E402
from research.advice.position import positions_in_game  # noqa: E402
from test_chiitoitsu import random_game  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402


def test_cand_tile_shapes():
    """打牌・立直つき打牌（2つの手の列、宣言に pai が付く形）・赤5・打牌でない手・読めない手。"""
    assert mva.cand_tile({"mjai": {"type": "dahai", "pai": "5mr"}}) == (mjai_to_tile("5m"), False)
    assert mva.cand_tile({"label": "reach_dahai", "mjai": [{"type": "reach"}, {"type": "dahai", "pai": "E"}]}) == (27, True)
    assert mva.cand_tile({"mjai": {"type": "reach", "pai": "9s"}}) == (mjai_to_tile("9s"), True)
    # mikiri が実際に返す形（12/28 の PC の probe）
    assert mva.cand_tile({"action_id": 184, "prob": 2.7e-09, "label": "reach+dahai 1p (tedashi)",
                          "mjai": {"type": "reach_dahai", "actor": 1, "pai": "1p", "tsumogiri": False}}) == (mjai_to_tile("1p"), True)
    assert mva.cand_tile({"label": "dahai 1p (tedashi)", "mjai": {"type": "dahai", "actor": 1, "pai": "1p", "tsumogiri": False}}) == (mjai_to_tile("1p"), False)
    assert mva.cand_tile({"label": "hora", "mjai": {"type": "hora"}}) == (None, False)
    assert mva.cand_tile({"label": "none", "mjai": None}) == (None, False)
    for bad in ({"label": "reach_dahai", "mjai": {"type": "reach"}}, {"mjai": None}):
        try:
            mva.cand_tile(bad)
        except ValueError:
            continue
        raise AssertionError(f"読めない候補で止まらない: {bad}")
    print("候補の読み方: OK")


def test_tile_probs_sum():
    res = {"top_k": [{"prob": 0.2, "mjai": {"type": "dahai", "pai": "5p"}},
                     {"prob": 0.5, "mjai": {"type": "dahai", "pai": "5pr", "tsumogiri": True}},
                     {"prob": 0.25, "label": "reach_dahai", "mjai": [{"type": "reach"}, {"type": "dahai", "pai": "N"}]},
                     {"prob": 0.05, "label": "hora", "mjai": {"type": "hora"}}]}
    probs, total, top = mva.tile_probs(res)
    assert abs(probs[mjai_to_tile("5p")] - 0.7) < 1e-9 and abs(probs[30] - 0.25) < 1e-9
    assert abs(total - 1.0) < 1e-9 and top == {"tile": mjai_to_tile("5p"), "reach": False, "kind": "dahai"}
    print("確率の足し方（赤5・立直つき）: OK")


def make_case(tmp, n_games=12, seed=5, break_one=False):
    """PC と同じ形のファイル（gz の JSONL）で、1半荘から1局面の試験の組と相談の出力を作る。"""
    rnd = random.Random(seed)
    rows, outs, expect = [], [], {"calm": [0, 0], "hes": [0, 0], "agree": 0}
    for gi in range(n_games):
        ev = random_game(rnd, n_kyoku=2)
        if gi == 0:   # 赤5を1つ混ぜる
            for e in ev:
                if e.get("type") in ("tsumo", "dahai") and e.get("pai") == "5m":
                    e["pai"] = "5mr"
        ev[0]["names"] = ["Miai B"] * 4 if gi == 1 else ev[0]["names"]
        path = tmp / f"g{gi}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for e in ev:
                f.write(json.dumps(e) + "\n")
        gid = ev[0]["game_uuid"]
        cands = [p for p in positions_in_game(ev, path, gid) if p["dahai_n"] > 0]
        p = rnd.choice(cands)
        row = {k: p[k] for k in ("g", "file", "ky", "seat", "dahai_n", "observed")}
        row["position"] = p["position"]
        # 作り物の Miai は直前のツモの牌に 0.9。it_01000 の1位は、半分はそのツモの牌、半分は別の牌にする。
        tsumo = _prev_tsumo(ev, p)
        it_top = tsumo if gi % 2 == 0 else (tsumo + 1) % 34
        hes = gi % 3 == 0
        outs.append({"id": mva.row_id(row), "observed": p["observed"], "main_top": it_top, "conf": {"hesitate": hes},
                     "overall_non_discard": None})
        key = "hes" if hes else "calm"
        expect[key][1] += 1
        expect[key][0] += it_top != tsumo
        expect["agree"] += it_top == tsumo
        if break_one and gi == 3:
            row["dahai_n"] += 1      # 局面の取り違え（observed と牌譜の打牌がずれるはず）
            outs[-1]["id"] = mva.row_id(row)
        rows.append(row)
    for name, data in (("test.jsonl.gz", rows), ("out.jsonl.gz", outs)):
        mva.write_jsonl(tmp / name, data)
    return expect


def _target_index(ev, p):
    hit = mva.target_and_prev(ev, p)
    assert hit is not None
    return hit


def _prev_tsumo(ev, p):
    _, pi = _target_index(ev, p)
    assert ev[pi]["type"] == "tsumo" and ev[pi]["actor"] == p["seat"]
    return mjai_to_tile(ev[pi]["pai"])


def run_tool(tmp, *extra):
    cmd = [sys.executable, str(ROOT / "tools" / "miai_vs_advice.py"), "--dry-run", "--workers", "4",
           "--positions", str(tmp / "test.jsonl.gz"), "--outputs", str(tmp / "out.jsonl.gz"), *extra]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        exp = make_case(tmp)
        r = run_tool(tmp, "--out", str(tmp / "res"))
        assert r.returncode == 0, r.stdout + r.stderr
        s = json.loads((tmp / "res" / "summary.json").read_text(encoding="utf-8"))
        assert s["positions"] == 12 and s["errors"] == 0 and s["mismatch_observed"] == 0
        assert abs(s["min_prob_total"] - 1.0) < 1e-9
        assert (s["p_calm"]["k"], s["p_calm"]["n"]) == tuple(exp["calm"]), (s["p_calm"], exp)
        assert (s["p_hesitate"]["k"], s["p_hesitate"]["n"]) == tuple(exp["hes"])
        assert s["agree_all"]["k"] == exp["agree"]
        assert s["excluded_from_q"] == 1     # 2局目は全席が Miai 系の名前で、迷うの印が無い
        rows = mva.read_jsonl(tmp / "res" / "rows.jsonl.gz")
        assert all(r["log_dahai"] == r["observed"] for r in rows)
    print("端から端（12局面、赤5・Miai 系の名前・迷うの印）: OK")


def test_stops_on_mismatch():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_case(tmp, break_one=True)
        r = run_tool(tmp, "--out", str(tmp / "res"))
        assert r.returncode == 2 and "止める" in r.stdout, r.stdout + r.stderr
        assert not (tmp / "res").exists()
    print("局面の取り違えで集計の前に止まる: OK")


def test_stops_when_outputs_missing():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        make_case(tmp)
        outs = mva.read_jsonl(tmp / "out.jsonl.gz")[:-1]
        mva.write_jsonl(tmp / "out.jsonl.gz", outs)
        r = run_tool(tmp)
        assert r.returncode != 0 and "止める" in (r.stdout + r.stderr)
    print("相談の出力が足りないと止まる: OK")


def test_wilson():
    lo, hi = mva.wilson(5, 215)
    assert 0.009 < lo < 0.011 and 0.052 < hi < 0.055, (lo, hi)
    print("Wilson の区間: OK")


if __name__ == "__main__":
    test_cand_tile_shapes()
    test_tile_probs_sum()
    test_wilson()
    test_end_to_end()
    test_stops_on_mismatch()
    test_stops_when_outputs_missing()
    print("すべて OK")

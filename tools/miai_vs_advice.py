"""相談の試験の組の各局面で、it_01000 の1位の打牌を Miai J がどう見るかを数える（holojan/move-agreement-plan-20261228.md）。

牌譜を、その局面の席から見た形（ほかの席の配牌とツモを '?'）に直して Miai のセッションに順に流し、
局面の打牌の直前（その席のツモか鳴き）に Miai が返す手ごとの確率（top_k の prob）を取る。
打牌ごとの確率は、同じ牌の種類の手（ツモ切り・手出し・立直つき）の prob の和。赤5は5と同じ種類。

  python tools/miai_vs_advice.py --bindings %MIKIRI_BINDINGS% --lib %MIKIRI_LIB% --model %MIKIRI_MODEL% --bot J ^
      --positions runs\\advice-v1\\test.jsonl.gz --outputs runs\\advice-v1\\test-shape.jsonl.gz --workers 10 --out runs\\advice-miai

--probe 3 を付けると、最初の3局面の Miai の生の結果（top_k）を表示して止まる（集計も書き込みもしない）。
--dry-run を付けると mikiri を読まずに、作り物の返事で取り出しと集計だけを確かめる。

自分で止まる線（集計の前に止まる）:
  - 牌譜から取った「その番の実際の打牌」が、相談の出力の observed と全局面で同じ（局面の取り違えが無い）
  - Miai のエラー 0、結果が取れなかった局面 0、読めなかった候補 0、候補の確率の和が 0.95 以上
Miai の手と確率は評価にだけ使う（学習の答えにしない。Miai Model License 1.0 の第1節）。
"""
import argparse
import gzip
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from miai_speed import masked, read_events  # noqa: E402
from research.chiitoitsu.replay import walk  # noqa: E402
from tileeff.tiles import mjai_to_tile  # noqa: E402

BAD = 0.01                                   # Miai の検討画面の「悪手」と同じ線（確率 1% 未満）
EXCLUDE_NAME = re.compile(r"miai|distill|pxr", re.I)   # 手本から外した打ち手（反証の q から外す）


def read_jsonl(path):
    data = Path(path).read_bytes()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]


def write_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def row_id(r):
    return f"{r['g']}:{r['ky']}:{r['seat']}:{r['dahai_n']}"


def cand_tile(c):
    """候補の手の打牌の種類（0〜33）と立直つきか。打牌を含まない手は (None, False)。読めなければ ValueError。"""
    m = c.get("mjai")
    acts = m if isinstance(m, list) else [m] if isinstance(m, dict) else []
    reach = any(a.get("type") in ("reach", "reach_dahai") for a in acts) or "reach" in str(c.get("label", "")).lower()
    for a in acts:
        if a.get("type") == "reach_dahai" and a.get("pai"):   # mikiri の形（12/28 に PC の probe で確かめた）
            return mjai_to_tile(a["pai"]), True
    for a in acts:
        if a.get("type") == "dahai" and a.get("pai"):
            return mjai_to_tile(a["pai"]), reach
    for a in acts:
        if a.get("type") == "reach" and a.get("pai"):     # 宣言と打牌が1つの手に入っている形
            return mjai_to_tile(a["pai"]), True
    if reach:
        raise ValueError(f"立直の手に打牌が見つからない: {c}")
    if not acts and c.get("label") is None:
        raise ValueError(f"手が読めない: {c}")
    return None, False


def tile_probs(result):
    """Miai の結果から {打牌の種類: 確率}、確率の和、1位の手（種類か手の名前）、1位が立直つきか。"""
    probs, total, top = {}, 0.0, None
    cands = sorted(result.get("top_k") or [], key=lambda c: -float(c.get("prob", 0)))
    for i, c in enumerate(cands):
        p = float(c.get("prob", 0))
        total += p
        t, reach = cand_tile(c)
        if i == 0:
            m = c.get("mjai")
            name = (m[0] if isinstance(m, list) and m else m or {}).get("type") if isinstance(m, (dict, list)) else c.get("label")
            top = {"tile": t, "reach": reach, "kind": "dahai" if t is not None else name}
        if t is not None:
            probs[t] = probs.get(t, 0.0) + p
    return probs, total, top


def target_and_prev(events, row):
    """その局面の打牌のイベントの位置と、その直前のイベントの位置。見つからなければ None。"""
    idx = {id(e): i for i, e in enumerate(events)}
    for k, ky, e in walk(events):
        if (e.get("type") == "dahai" and ky == row["ky"] and e.get("actor") == row["seat"]
                and k.dahai_n[row["seat"]] == row["dahai_n"]):
            i = idx[id(e)]
            return i, i - 1
    return None


class StubSession:
    """--dry-run とテスト用。自分のツモでツモ切り 0.6・同じ牌で立直 0.3・和了 0.1、自分の鳴きで consumed の最初の牌 1.0。"""

    def __init__(self, seat):
        self.seat = seat

    def feed(self, ev):
        if ev.get("actor") == self.seat and ev.get("type") == "tsumo":
            p = ev["pai"]
            assert p != "?"
            return {"acted": True, "reply": {"type": "dahai", "actor": self.seat, "pai": p, "tsumogiri": True}, "top_k": [
                {"prob": 0.6, "label": "dahai", "mjai": {"type": "dahai", "actor": self.seat, "pai": p, "tsumogiri": True}},
                {"prob": 0.3, "label": f"reach+dahai {p} (tsumogiri)",
                 "mjai": {"type": "reach_dahai", "actor": self.seat, "pai": p, "tsumogiri": True}},
                {"prob": 0.1, "label": "hora", "mjai": {"type": "hora", "actor": self.seat}}]}
        if ev.get("actor") == self.seat and ev.get("type") in ("chi", "pon"):
            p = ev["consumed"][0]
            return {"acted": True, "top_k": [{"prob": 1.0, "label": "dahai", "mjai": {"type": "dahai", "pai": p}}]}
        if ev.get("type") == "tsumo" and ev.get("actor") != self.seat:
            assert ev["pai"] == "?"
        return {"acted": False, "reply": {"type": "none"}, "top_k": []}

    def close(self):
        pass


def one(row, out_row, new_session):
    """1局面。結果の行（エラーなら error に理由）。"""
    rec = {"id": row_id(row), "file": row["file"], "seat": row["seat"], "observed": out_row["observed"],
           "it_top": out_row["main_top"], "hesitate": bool((out_row.get("conf") or {}).get("hesitate")),
           "overall_non_discard": out_row.get("overall_non_discard")}
    try:
        events = read_events(row["file"])
        names = next((e.get("names") for e in events if e.get("type") == "start_game"), None) or []
        rec["player"] = names[row["seat"]] if len(names) > row["seat"] else None
        hit = target_and_prev(events, row)
        if hit is None:
            rec["error"] = "局面の打牌が牌譜に見つからない"
            return rec
        ti, pi = hit
        rec["log_dahai"] = mjai_to_tile(events[ti]["pai"])
        prev = events[pi]
        if not (prev.get("actor") == row["seat"] and prev.get("type") in ("tsumo", "chi", "pon")):
            rec["error"] = f"直前が自分のツモか鳴きでない（{prev.get('type')}）"
            return rec
        sess = new_session(row["seat"])
        try:
            res = None
            for ev in events[:ti]:
                res = sess.feed(masked(ev, row["seat"]))
        finally:
            sess.close()
        if not res or not res.get("top_k"):
            rec["error"] = "Miai の結果が取れない"
            return rec
        probs, total, top = tile_probs(res)
        rec.update({"miai_top": top, "prob_total": total,
                    "p_it": probs.get(rec["it_top"], 0.0), "p_obs": probs.get(rec["observed"], 0.0),
                    "miai_probs": {str(t): round(p, 6) for t, p in sorted(probs.items(), key=lambda kv: -kv[1])[:8]}})
    except ValueError as e:
        rec["error"] = f"読めない候補: {str(e)[:160]}"
    except Exception as e:     # Miai や牌譜の読み込みで止まった局面は数える
        rec["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return rec


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def share(rows, key):
    k = sum(1 for r in rows if key(r))
    return {"k": k, "n": len(rows), "rate": k / len(rows) if rows else float("nan"), "wilson95": wilson(k, len(rows))}


def summarize(recs):
    ok = [r for r in recs if "error" not in r]
    calm = [r for r in ok if not r["hesitate"]]
    hes = [r for r in ok if r["hesitate"]]
    base = [r for r in calm if not (r.get("player") and EXCLUDE_NAME.search(r["player"]))]
    agree = lambda r: r["miai_top"]["tile"] == r["it_top"]   # noqa: E731
    return {
        "positions": len(recs), "ok": len(ok), "errors": len(recs) - len(ok),
        "mismatch_observed": sum(1 for r in ok if r["log_dahai"] != r["observed"]),
        "min_prob_total": min((r["prob_total"] for r in ok), default=float("nan")),
        "bad_line": BAD,
        "p_calm": share(calm, lambda r: r["p_it"] < BAD),                 # 主: 迷うの印が無い局面の悪手の割合
        "q_calm_observed": share(base, lambda r: r["p_obs"] < BAD),        # 反証: 牌譜の手（Miai 系・pxr を除く）
        "p_hesitate": share(hes, lambda r: r["p_it"] < BAD),              # 記録
        "agree_all": share(ok, agree), "agree_calm": share(calm, agree), "agree_hesitate": share(hes, agree),
        "miai_top_not_discard": sum(1 for r in ok if r["miai_top"]["tile"] is None),
        "miai_top_reach": sum(1 for r in ok if r["miai_top"]["reach"]),
        "excluded_from_q": len(calm) - len(base),
        "error_examples": [f"{r['id']} {r['error']}" for r in recs if "error" in r][:10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bindings", type=Path)
    ap.add_argument("--lib", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--bot", default="J")
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = read_jsonl(args.positions)
    outs = {o["id"]: o for o in read_jsonl(args.outputs)}
    missing = [row_id(r) for r in rows if row_id(r) not in outs]
    if missing or len(outs) != len(rows):
        sys.exit(f"止める: 局面 {len(rows)} と相談の出力 {len(outs)} が合わない（出力に無い局面 {len(missing)}）")

    if args.dry_run:
        new_session = StubSession
    else:
        sys.path.insert(0, str(args.bindings))
        from mikiri import MikiriLibrary
        model = MikiriLibrary(args.lib).load_file(args.model)
        new_session = lambda s: model.new_mjai_session(seat=s, bot=args.bot, top_k=args.top_k)   # noqa: E731

    if args.probe:
        for r in rows[:args.probe]:
            events = read_events(r["file"])
            hit = target_and_prev(events, r)
            if hit is None:
                print(row_id(r), "局面が見つからない")
                continue
            sess = new_session(r["seat"])
            try:
                res = None
                for ev in events[:hit[0]]:
                    res = sess.feed(masked(ev, r["seat"]))
            finally:
                sess.close()
            print(row_id(r), "直前", events[hit[1]].get("type"), "牌譜の打牌", events[hit[0]].get("pai"))
            print(json.dumps({"reply": (res or {}).get("reply"), "top_k": (res or {}).get("top_k")}, ensure_ascii=False)[:3000])
        return

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        recs = list(ex.map(lambda r: one(r, outs[row_id(r)], new_session), rows))
    s = summarize(recs)
    stop = []
    if s["errors"]:
        stop.append(f"結果が取れなかった局面 {s['errors']}")
    if s["mismatch_observed"]:
        stop.append(f"牌譜の打牌と observed が違う局面 {s['mismatch_observed']}")
    if s["ok"] and s["min_prob_total"] < 0.95:
        stop.append(f"候補の確率の和の最小 {s['min_prob_total']:.3f}（top_k が足りない）")
    if stop:
        print("止める（集計は書かない）: " + "、".join(stop))
        for e in s["error_examples"]:
            print("  ", e)
        sys.exit(2)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out / "rows.jsonl.gz", recs)
        (args.out / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

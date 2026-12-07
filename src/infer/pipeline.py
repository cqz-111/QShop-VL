"""
一页搜索结果是怎么排出来的（精排流水线，不导 torch）
=================================================
    ① 召回      catalog.py 给 N 件候选
    ② 分档      分类模型逐件读四个标签的后验，取最大的那个当等级
    ③ 档内排序  E 档、S 档内部用排序模型两两比，每一对正反各问一次
    ④ 出页      E → S → C；I 不展示，只报件数

engine.py（真模型）和 mock.py（假模型）都提供同样两个方法，这个文件对两者一视同仁：
    classify(key, query, product)   -> {"p": {标签: 概率}, "label": 标签, "latency_ms": int}
    ab(key, query, product_a, product_b) -> {"logp_a", "logp_b", "pred", "latency_ms"}

为什么每一对要问两遍：A/B 题有位置偏置。设模型对内容的偏好是 c、对字母 A 的偏爱是 b，
i 放在 A 槽时 margin ≈ c + b，放在 B 槽时 ≈ c − b，两次相加得 2c，b 正好抵消
（第七课 7.12.1 的「两序合成」）。每件商品的得分 = 它在所有对局里合成 margin 之和。
"""
import time

from src.infer.common import LABELS, assemble_page


def slim(item: dict) -> dict:
    """推给前端的字段。"""
    keys = ("product_id", "product_title", "product_image", "image_ok", "source",
            "recall_score", "gold", "label", "p", "latency_ms")
    return {k: item.get(k) for k in keys}


def rank_group(engine, key: str, query: str, items: list[dict], grade: str,
               on_pair=None) -> tuple[list[dict], dict]:
    """
    档内排序：两两比，每对正反两序，按合成 margin 之和排先后。
    n 件要 n(n-1)/2 对、n(n-1) 次前向。平分时保持分类后验的顺序。
    """
    n = len(items)
    score, wins, locked = [0.0] * n, [0] * n, 0
    total, done = n * (n - 1) // 2, 0
    for i in range(n):
        for j in range(i + 1, n):
            r1 = engine.ab(key, query, items[i], items[j])     # i 在 A 槽
            r2 = engine.ab(key, query, items[j], items[i])     # i 在 B 槽
            s = (r1["logp_a"] - r1["logp_b"]) + (r2["logp_b"] - r2["logp_a"])
            score[i] += s
            score[j] -= s
            if s > 0:
                wins[i] += 1
            elif s < 0:
                wins[j] += 1
            if r1["pred"] == r2["pred"]:                       # 两遍答同一个字母 = 位置锁死
                locked += 1
            done += 1
            if on_pair:
                on_pair(done, total)
    order = sorted(range(n), key=lambda t: (-score[t], t))
    ranked = []
    for pos, t in enumerate(order):
        it = dict(items[t])
        it["rank_score"] = round(score[t], 3)
        it["rank_wins"] = wins[t]
        it["rank_games"] = n - 1
        it["moved"] = t - pos                                  # 正数 = 排序后往前挪了几位
        ranked.append(it)
    return ranked, {"grade": grade, "n": n, "pairs": total, "forwards": 2 * total,
                    "locked": locked}


def run(engine, query: str, candidates: list[dict], pipeline: tuple[str, str],
        k: int = 6, emit=None) -> dict:
    """跑完一页。emit(event, data) 每一步回调一次，server.py 靠它做流式推送。"""
    emit = emit or (lambda ev, data: None)
    cls_key, rank_key = pipeline
    t0 = time.time()

    # ② 分档
    graded = []
    for i, c in enumerate(candidates):
        r = engine.classify(cls_key, query, c)
        item = {**c, **r}
        graded.append(item)
        emit("graded", {"i": i, "n": len(candidates), "item": slim(item)})
    t_cls = time.time() - t0

    zones = {lab: sorted([x for x in graded if x["label"] == lab], key=lambda x: -x["p"][lab])
             for lab in LABELS}
    emit("zoned", {lab: [x["product_id"] for x in zones[lab]] for lab in LABELS})

    # ③ 档内排序，只排 E 和 S
    stats = []
    t1 = time.time()
    for lab in ("Exact", "Substitute"):
        group = zones[lab]
        if len(group) < 2:
            continue
        head, tail = group[:k], group[k:]

        def on_pair(done, total, lab=lab):
            emit("rank_progress", {"grade": lab, "done": done, "total": total})

        ranked, st = rank_group(engine, rank_key, query, head, lab, on_pair)
        zones[lab] = ranked + tail
        st["skipped"] = len(tail)
        stats.append(st)
        emit("ranked", {"grade": lab, "order": [x["product_id"] for x in zones[lab]],
                        "detail": {x["product_id"]: {"score": x.get("rank_score"),
                                                     "wins": x.get("rank_wins"),
                                                     "games": x.get("rank_games"),
                                                     "moved": x.get("moved")}
                                   for x in ranked},
                        "stats": st})
    t_rank = time.time() - t1

    # ④ 出页
    page, hidden = assemble_page(zones)
    result = {
        "page": [x["product_id"] for x in page],
        "hidden": [x["product_id"] for x in hidden],
        "rank_stats": stats,
        "timing": {"classify_s": round(t_cls, 2), "rank_s": round(t_rank, 2),
                   "n_classify": len(candidates),
                   "n_forward_rank": sum(s["forwards"] for s in stats)},
    }
    emit("done", result)
    return result
"""
假模型（不导 torch，不用卡）
===========================
和 engine.InferEngine 提供同样的 classify / ab 两个方法，用来在无卡模式下改界面、录流程。
没有它，每改一行 CSS 都要等一两分钟加载模型、再占着卡。

行为按课件实测值标定，不是随手编的随机数：
  · 分档：每一类的召回率取第六课 6.11（SFT、CS）和第七课 7.12（J）的实测。
    判错时往哪一类错，也按实测的方向：CS 把边缘商品推向 I，SFT 和 J 更多错成 S。
  · 排序：SFT 偏爱字母 A，内容差距小的对会被位置锁死（第七课同档 400 对里锁 A 117 对）；
    J 的位置偏置接近 0，主要看内容。
同一个 (模型, query, 商品) 每次结果都一样，刷新页面不会变。
带标注、又在第六课评测集里的候选（演示词的首屏基本都是），分档直接重放评测落盘的后验，
和上卡时页面上的读数一致；其余候选才按上面的召回率编。

⚠ 页面上会常驻一条「MOCK 模式」横幅。mock 只负责让界面有东西可看，数字以课件为准。
"""
import hashlib
import math
import os
import re
import time

from src.infer.catalog import load_cls_eval
from src.infer.common import LABELS, MODELS

# 每一类的召回率：(Exact, Substitute, Complement, Irrelevant)
RECALL = {
    "sft": (0.781, 0.626, 0.500, 0.674),    # 6.11
    "cs":  (0.763, 0.482, 0.400, 0.830),    # 6.11
    "j":   (0.780, 0.679, 0.500, 0.549),    # 7.12（E、C 没单独报，取 SFT 附近的值）
}
# 判错时错成哪一类：{真实标签: {错成的标签: 权重}}
ERR = {
    "sft": {"Exact": {"Substitute": .75, "Irrelevant": .15, "Complement": .10},
            "Substitute": {"Exact": .45, "Irrelevant": .40, "Complement": .15},
            "Complement": {"Substitute": .45, "Irrelevant": .35, "Exact": .20},
            "Irrelevant": {"Substitute": .60, "Exact": .25, "Complement": .15}},
    "cs":  {"Exact": {"Substitute": .55, "Irrelevant": .40, "Complement": .05},
            "Substitute": {"Irrelevant": .70, "Exact": .25, "Complement": .05},
            "Complement": {"Irrelevant": .60, "Substitute": .30, "Exact": .10},
            "Irrelevant": {"Substitute": .60, "Exact": .25, "Complement": .15}},
}
ERR["j"] = ERR["sft"]

# 排序：margin = 内容系数 × (q_A − q_B) + 位置偏置 + 噪声
AB_PROFILE = {"sft": (4.0, 1.2, 0.5), "j": (8.0, 0.05, 0.5), "cs": (4.0, 1.2, 0.5)}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _u(*parts) -> float:
    """确定性的 [0,1) 均匀数。"""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def _gauss(*parts) -> float:
    u1, u2 = max(_u(*parts, 1), 1e-9), _u(*parts, 2)
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def _pseudo_gold(query: str, product: dict) -> str:
    """没有标注的商品（BM25 补的）按标题和搜索词的重合度编一个等级。"""
    q = set(TOKEN_RE.findall(query.lower()))
    t = set(TOKEN_RE.findall((product.get("product_title") or "").lower()))
    f = len(q & t) / max(len(q), 1)
    u = _u("gold", query, product.get("product_id"))
    if f >= 0.99:
        return "Exact" if u < 0.8 else "Substitute"
    if f >= 0.6:
        return "Substitute" if u < 0.7 else "Exact"
    if f >= 0.3:
        return "Complement" if u < 0.5 else "Irrelevant"
    return "Irrelevant"


class MockEngine:
    mode = "mock"

    def __init__(self):
        self.loaded = [k for k, (_, _, sub) in MODELS.items() if sub]
        self.delay_cls = float(os.environ.get("MOCK_DELAY_CLS", "0.06"))
        self.delay_ab = float(os.environ.get("MOCK_DELAY_AB", "0.04"))
        self.replay = {k: load_cls_eval(k) for k in ("cs", "sft")}   # 评测文件不在就是空的

    def load(self):
        n = len(self.replay["cs"])
        print("MOCK 模式：不加载模型。" + (f"评测集里的 {n} 条候选重放 CS 的评测后验，其余按实测召回率编"
                                         if n else "读数按课件实测召回率编"))
        return self

    def classify(self, key: str, query: str, product: dict) -> dict:
        t0 = time.time()
        r = self.replay.get(key, {}).get((query, product.get("product_image")))
        if r:
            time.sleep(self.delay_cls)
            return {"p": {lab: r["p"][i] for i, lab in enumerate(LABELS)}, "label": r["pred"],
                    "latency_ms": int((time.time() - t0) * 1000)}
        gold = product.get("gold") or _pseudo_gold(query, product)
        pid = product.get("product_id")
        rec = RECALL[key][LABELS.index(gold)]
        if _u(key, "hit", query, pid) < rec:
            pred = gold
        else:
            r, acc = _u(key, "err", query, pid), 0.0
            pred = gold
            for lab, w in ERR[key][gold].items():
                acc += w
                if r < acc:
                    pred = lab
                    break
        top = 0.55 + 0.42 * _u(key, "top", query, pid)
        rest = [lab for lab in LABELS if lab != pred]
        w = [3.0 if lab == gold else 1.0 for lab in rest]
        p = {pred: top}
        for lab, wi in zip(rest, w):
            p[lab] = (1 - top) * wi / sum(w)
        time.sleep(self.delay_cls)
        return {"p": {lab: round(p[lab], 6) for lab in LABELS}, "label": pred,
                "latency_ms": int((time.time() - t0) * 1000)}

    def _quality(self, query: str, product: dict) -> float:
        return _u("quality", query, product.get("product_id"))

    def ab(self, key: str, query: str, pa: dict, pb: dict) -> dict:
        t0 = time.time()
        k_content, bias, noise = AB_PROFILE[key]
        c = self._quality(query, pa) - self._quality(query, pb)
        m = k_content * c + bias + noise * _gauss(key, query, pa.get("product_id"),
                                                   pb.get("product_id"))
        la, lb = -math.log1p(math.exp(-m)), -math.log1p(math.exp(m))
        time.sleep(self.delay_ab)
        return {"logp_a": la, "logp_b": lb, "pred": "A" if la >= lb else "B",
                "latency_ms": int((time.time() - t0) * 1000)}
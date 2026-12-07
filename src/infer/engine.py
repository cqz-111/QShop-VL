"""
推理引擎（精排层，要 GPU）
=========================
一个底座、两个 adapter 常驻显存：

    sft_merged_q35（第五课合并好的 SFT）
       ├─ cs ：分类 DPO 的 adapter（第六课）  → 分档
       └─ j  ：排序 DPO 的 adapter（第七课）  → 档内排序
    关掉 adapter（disable_adapter）露出来的就是 SFT 本身 → 口径自检用它核对底座

一、两个读数都照抄评测尺，一行都不自己发明
    分档  ← 第六课 eval_classification_score.py 的打分式尺：单次前向，读四个标签首 token
            的 logit，在四个数上做 log_softmax 得到后验，取最大的当等级。
            prompt 走第二课 build_sft_sample，消息结构走同一个 to_structured。
    排序  ← 第七课 eval_ranking.py 的 score_ab_single：单次前向，读最后一个位置上 A / B
            两个 token 的 log-softmax。prompt 用同一份 AB_TEMPLATE。
  照抄的意义：页面上每一个等级、每一个 margin，都能和课件里的评测结果逐条对上。
  对不对得上由口径自检（parity_*）来证明，不靠「应该一样」。

二、两个 adapter 只占一份底座的显存
    PeftModel.from_pretrained 挂第一个，load_adapter 挂第二个，set_adapter 切换只是换指针。
    约 9 GB 底座 + 两个 adapter（各几十 MB）。

三、set_adapter 改的是模型全局状态
    两个请求并发时，A 请求刚切到 cs，B 请求切到 j，A 的前向就跑在了 j 上——不报错，
    读数静默出错。所以所有前向都在 self._lock 里串行。单卡本来也只能串行，锁不损失吞吐。

用法：
  python src/infer/engine.py --check-bases                 # 只读 adapter_config.json，不用卡
  python src/infer/engine.py --parity 20 --parity-ab 10    # 口径自检，要卡
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QWEN_VL_ATTN_IMPL", "sdpa")   # head_dim=256，FA2 反向在 4090D 上过不去

import torch  # noqa: E402

from data.preprocess_sft import build_sft_sample                               # noqa: E402
from src.eval import eval_classification_score as cls_ruler                    # noqa: E402
from src.eval.eval_classification import extract_field, load_image             # noqa: E402
from src.eval.eval_ranking import (                                            # noqa: E402
    AB_TEMPLATE, PAIRWISE_MAX_PIXELS, ab_token_ids, build_prompt_parser, score_ab_single)
from src.eval.strict_pair_states import load_rows                              # noqa: E402
from src.infer.common import (                                                 # noqa: E402
    BASE_DIR, LABELS, MODELS, PARITY_FILES, abs_path, check_bases)

# common.py 里那份标签是副本（mock 不能 import 评测脚本），这里核对它没有分叉
assert LABELS == cls_ruler.LABELS, f"标签副本分叉：{LABELS} vs {cls_ruler.LABELS}"


class InferEngine:
    mode = "gpu"

    def __init__(self, base_dir: str = BASE_DIR):
        self.base_dir = str(abs_path(base_dir))
        self.model = None
        self.cls_processor = None      # 分档用：和 eval_classification_score.py 一样的构造方式
        self.ab_processor = None       # 排序用：和 eval_ranking.py 一样，来自 load_model_and_processor
        self.device = None
        self.loaded: list[str] = []
        self._lock = threading.Lock()

    # ---------- 加载 ----------
    def load(self):
        from peft import PeftModel
        from transformers import AutoProcessor

        from src.model.load_qwen_vl import load_model_and_processor

        t0 = time.time()
        print("=" * 60)
        print(f"底座: {self.base_dir}")
        problems = check_bases(self.base_dir)
        if problems:
            raise SystemExit("adapter 和底座对不上，不加载：\n  " + "\n  ".join(problems)
                             + "\n确认路径没问题、只是目录改过名的话：QSHOP_ALLOW_BASE_MISMATCH=1")

        self.model, self.ab_processor = load_model_and_processor(
            model_path=self.base_dir, use_lora=False, device_map="auto")
        self.cls_processor = AutoProcessor.from_pretrained(
            self.base_dir, trust_remote_code=True, max_pixels=cls_ruler.MAX_PIXELS)

        adapters = [(k, sub) for k, (_, _, sub) in MODELS.items() if sub]
        first_key, first_sub = adapters[0]
        self.model = PeftModel.from_pretrained(
            self.model, str(abs_path(first_sub)), adapter_name=first_key, is_trainable=False)
        for k, sub in adapters[1:]:
            self.model.load_adapter(str(abs_path(sub)), adapter_name=k, is_trainable=False)
        self.loaded = [k for k, _ in adapters]
        self.model.eval()
        self.device = next(self.model.parameters()).device

        tok = self.cls_processor.tokenizer
        first_ids = [tok.encode(w, add_special_tokens=False)[0] for w in LABELS]
        if len(set(first_ids)) != 4:
            raise SystemExit(f"四个标签的首 token 不互异：{first_ids}")
        self.label_ids = torch.tensor(first_ids, device=self.device)
        self.ab_ids = ab_token_ids(self.ab_processor)

        mem = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
        print(f"  adapter: {', '.join(self.loaded)}｜显存 {mem:.1f} GB｜{time.time() - t0:.0f}s")
        print("=" * 60)
        return self

    def _use(self, key: str):
        """返回进入该模型的上下文。key='sft' 时关掉全部 adapter，露出底座本身。"""
        if key == "sft":
            return self.model.disable_adapter()
        if key not in self.loaded:
            raise ValueError(f"没有挂 {key!r}；已挂：{self.loaded}")
        self.model.set_adapter(key)
        return _Null()

    # ---------- 分档：打分式分类尺 ----------
    def classify(self, key: str, query: str, product: dict) -> dict:
        sample = build_sft_sample(query=query, product_title=product["product_title"],
                                  product_image=product.get("product_image") or "",
                                  label="Exact")
        user_text, _ = cls_ruler.extract_user_and_gold(sample)
        imgs = [cls_ruler.load_image(p, str(ROOT)) for p in sample["images"]] \
            or [cls_ruler.blank_image()]
        messages = [{"role": "user", "content": cls_ruler.to_structured(user_text)}]
        text = self.cls_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.cls_processor(text=[text], images=imgs, return_tensors="pt")
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        t0 = time.time()
        with self._lock:
            with self._use(key), torch.no_grad():
                last = self.model(**inputs).logits[0, -1, :].float()
        logp = torch.log_softmax(last[self.label_ids], dim=-1)
        p = logp.exp().tolist()
        label = LABELS[int(torch.argmax(logp).item())]
        return {"p": dict(zip(LABELS, [round(x, 6) for x in p])), "label": label,
                "user_text": user_text, "latency_ms": int((time.time() - t0) * 1000)}

    # ---------- 排序：A/B 单次前向 ----------
    def ab(self, key: str, query: str, pa: dict, pb: dict) -> dict:
        prompt = AB_TEMPLATE.format(query=query, title_a=pa["product_title"],
                                    title_b=pb["product_title"])
        pil = [load_image(_img(pa)), load_image(_img(pb))]
        t0 = time.time()
        with self._lock:
            with self._use(key):
                la, lb = score_ab_single(self.model, self.ab_processor, prompt, pil,
                                         PAIRWISE_MAX_PIXELS, self.device, self.ab_ids)
        return {"logp_a": la, "logp_b": lb, "pred": "A" if la >= lb else "B",
                "latency_ms": int((time.time() - t0) * 1000)}


def _img(p: dict):
    x = p.get("product_image")
    return str(abs_path(x)) if x else None


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ==================== 口径自检 ====================
def parity_cls(engine: InferEngine, key: str, n: int = 20, tol: float = 2e-3) -> dict:
    """
    分档的口径自检：测试集前 n 条，engine.classify 的四维后验逐条对课件评测落盘的
    score_posteriors.json。要求 prompt 逐字相同、等级相同、四个概率差都在 tol 以内。
    """
    f = PARITY_FILES["cls"]
    data = json.loads(abs_path(f["data"]).read_text(encoding="utf-8"))[:n]
    ref = json.loads(abs_path(f[key]).read_text(encoding="utf-8"))
    bad, max_d = [], 0.0
    for i, rec in enumerate(data):
        msgs = rec["messages"]
        q, t = extract_field(msgs, "User query"), extract_field(msgs, "Product title")
        img = (rec.get("images") or [""])[0]
        mine = engine.classify(key, q, {"product_title": t, "product_image": img})
        stored_text, _ = cls_ruler.extract_user_and_gold(rec)
        if mine["user_text"] != stored_text:
            bad.append({"i": i, "why": "prompt 重建得不一样"})
            continue
        r = ref[i]
        d = max(abs(mine["p"][lab] - r["p"][j]) for j, lab in enumerate(LABELS))
        max_d = max(max_d, d)
        if mine["label"] != r["pred"] or d > tol:
            bad.append({"i": i, "engine": mine["label"], "评测": r["pred"], "max|Δp|": round(d, 5)})
    return {"model": key, "n": len(data), "same": len(data) - len(bad),
            "max_dp": round(max_d, 6), "mismatch": bad[:5], "ok": not bad}


def parity_rank(engine: InferEngine, key: str, n: int = 10, tol: float = 2e-3) -> dict:
    """
    排序的口径自检：同档测试集前 n 对（原序），engine.ab 算出的 margin
    = logp(chosen) − logp(rejected)，逐对比第七课落盘的 pp3t_intra_*.json。
    """
    f = PARITY_FILES["rank"]
    pairs = json.loads(abs_path(f["data"]).read_text(encoding="utf-8"))[:n]
    rows = load_rows(str(abs_path(f[key])))
    parser = build_prompt_parser()
    bad, max_d = [], 0.0
    for i, s in enumerate(pairs):
        g = parser.match(s["prompt"]).groupdict()
        ia, ib = (s.get("images") or [None, None])[:2]
        r = engine.ab(key, g["query"], {"product_title": g["title_a"], "product_image": ia},
                      {"product_title": g["title_b"], "product_image": ib})
        m = (r["logp_a"] - r["logp_b"]) * (1 if s["chosen"] == "A" else -1)
        ref = rows[i]
        if ref["chosen"] != s["chosen"]:
            bad.append({"i": i, "why": "评测文件和数据文件不是同一份"})
            continue
        d = abs(m - ref["margin"])
        max_d = max(max_d, d)
        if d > tol or (m >= 0) != (ref["margin"] >= 0):
            bad.append({"i": i, "engine": round(m, 4), "评测": round(ref["margin"], 4)})
    return {"model": key, "n": len(pairs), "same": len(pairs) - len(bad),
            "max_dmargin": round(max_d, 6), "mismatch": bad[:5], "ok": not bad}


def run_parity(engine: InferEngine, n_cls: int, n_ab: int) -> bool:
    """四项自检全过才返回 True。server.py 启动时也调这个。"""
    results = []
    if n_cls:
        results += [parity_cls(engine, k, n_cls) for k in ("cs", "sft")]
    if n_ab:
        results += [parity_rank(engine, k, n_ab) for k in ("j", "sft")]
    for r in results:
        what = "分档" if "max_dp" in r else "排序"
        diff = r.get("max_dp", r.get("max_dmargin"))
        print(f"  [口径自检] {what} {r['model']:<3} {r['same']}/{r['n']} 一致  最大偏差 {diff}"
              f"  {'✓' if r['ok'] else '✗'}")
        for m in r["mismatch"]:
            print(f"      {m}")
    return all(r["ok"] for r in results)


def main():
    ap = argparse.ArgumentParser(description="推理引擎：底座核对与口径自检")
    ap.add_argument("--base", default=BASE_DIR)
    ap.add_argument("--check-bases", action="store_true", help="只核对底座，不加载模型")
    ap.add_argument("--parity", type=int, default=0, help="分档自检条数")
    ap.add_argument("--parity-ab", type=int, default=0, help="排序自检对数")
    args = ap.parse_args()

    if args.check_bases:
        problems = check_bases(args.base)
        print("底座核对通过" if not problems else "✗ " + "\n✗ ".join(problems))
        sys.exit(1 if problems else 0)

    eng = InferEngine(args.base).load()
    ok = run_parity(eng, args.parity, args.parity_ab)
    print("口径一致" if ok else "⛔ 口径对不上，先别开服务")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
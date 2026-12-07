#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
教师模型逐件打分（teacher per-item scoring，0–9 量表，G-Eval 式概率加权期望）
============================================================================
两种模式：
  --mode intragrade（主线，默认）：告诉教师这件商品的 ESCI 等级（只做 E / S），
      只在该等级内部打 0–9 分；同一 query 同一等级的两件商品比分数造偏好对。
  --mode esci：不给等级，0–9 对齐 ESCI 四档（7–9 E / 4–6 S / 2–3 C / 0–1 I），
      只作参照，不再作为教师闸门。
对比线教师方案（档 G §05 第 16 轮）第 0 步。一次前向，不调 generate()：
在答案位置读出数字 0–9 的概率，p10 归一后取期望分 score = Σ d·p(d)。

量表对齐 ESCI：7–9 Exact / 4–6 Substitute / 2–3 Complement / 0–1 Irrelevant。
教师的四类判断 = 四个区间概率质量的 argmax（和学生「四标签首 token argmax」同构）。

输入两种格式都认：
  * 原始行：{query, product_id, product_title, product_image, label}（data/train.json 等）
  * SFT 行：{messages:[user, assistant], images:[path]}（data/sft_val.json 等），
    从 user 文本里按 "User query: … / Product title: …" 抠出 query 和标题

硬闸门（脚本自己停）
  一  数字 0–9 在该 tokenizer 下各是单 token 且互异
  二  首条 prompt 打印给人眼看；Qwen 系必须以 </think>\\n\\n 结尾（关思考）
  三  数字质量 digit_mass（10 个数字在全词表上的概率和）中位数 < 0.9 时报警：
      说明模型在答案位置不想答数字，期望分不可信

非 Qwen 教师（GLM / Gemma 等）两个可选开关，默认关闭，不影响 Qwen 的行为：
  --answer-prefix  接在对话模板末尾的答案前缀（支持 \\n 转义），
                   用于模型在答案位置先吐格式 token（如 <|begin_of_box|>、换行）的情况
  --max-pixels     送进 processor 之前按原比例把图缩到这个像素数以内，
                   让各教师的看图预算和 Qwen 的 max_pixels 一致
首件会打印诊断：原图 / 实际送入尺寸、输入 token 数、答案位置 top-5 token，
决定前缀时看这一行。

用法见文件末尾 USAGE。
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

GRADES = ["E", "S", "C", "I"]
GRADE_NAME = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}
DIGIT_GRADE = {9: "E", 8: "E", 7: "E", 6: "S", 5: "S", 4: "S", 3: "C", 2: "C", 1: "I", 0: "I"}
MAX_PIXELS = 262144
ATTN_IMPL = "sdpa"

PROMPT = """You are an expert annotator for Amazon product search relevance, following the ESCI guidelines.
Rate how well the product matches the search query on a 0-9 scale:
- 7 to 9 (Exact): relevant and satisfies all query specifications (product type, brand, model, size, quantity, color). 9 = perfect match.
- 4 to 6 (Substitute): somewhat relevant; fails some specification but could serve as a functional substitute. Higher = closer to what was asked.
- 2 to 3 (Complement): does not fulfill the query, but is typically used together with a product that does.
- 0 to 1 (Irrelevant): irrelevant, or fails a central aspect of the query.
Check in order: product type, brand, model/specs/quantity, whether the image and the title agree.
Query: {query}
Product title: {title}
Answer with a single digit from 0 to 9."""

INTRA_PROMPTS = {
    "E": """You are an expert annotator for Amazon product search relevance.
This product has already been judged an EXACT match for the search query: it is the kind of product the query asks for.
Among exact matches, rate how well this particular product fits the query on a 0-9 scale:
- 9: fits every stated and implied detail of the query (brand, model, size, quantity, color, variant), and the image agrees with the title.
- 6 to 8: fits the query, but some details are unstated, unverifiable, or slightly generic.
- 3 to 5: acceptable but noticeably weaker: a detail is missing or only partly matches.
- 0 to 2: a detail clearly conflicts with the query (the exact-match judgment may be wrong).
Query: {query}
Product title: {title}
Answer with a single digit from 0 to 9.""",
    "S": """You are an expert annotator for Amazon product search relevance.
This product has already been judged a SUBSTITUTE for the search query: it is not exactly what was asked for, but could serve a similar purpose.
Among substitutes, rate how good a substitute this particular product is on a 0-9 scale:
- 9: nearly equivalent; differs only in a minor detail, and most shoppers would accept it.
- 6 to 8: a good substitute with a small trade-off (different brand, size, or quantity).
- 3 to 5: a partial substitute; it serves the purpose with clear compromises.
- 0 to 2: barely serves the purpose (the substitute judgment may be wrong).
Query: {query}
Product title: {title}
Answer with a single digit from 0 to 9.""",
}

SFT_RE = re.compile(r"User query:\s*(.*?)\s*\n\s*Product title:\s*(.*?)\s*\n\s*Question:", re.S)


def log(msg):
    print(msg, flush=True)


def die(msg):
    log("\n[停] " + msg)
    sys.exit(1)


def grade_of(label):
    s = str(label or "").strip()
    return s[0].upper() if s and s[0].upper() in GRADES else "?"


def normalize(rec, i):
    """两种输入格式统一成 {query, title, image, grade, pid}。"""
    if "messages" in rec:
        user, gold = None, None
        for m in rec["messages"]:
            c = m.get("content")
            if not isinstance(c, str):
                c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
            if m.get("role") == "user" and user is None:
                user = c
            elif m.get("role") == "assistant" and gold is None:
                gold = c
        mt = SFT_RE.search(user or "")
        if not mt:
            die(f"第 {i} 条 SFT 记录抠不出 query / 标题。user 文本前 300 字：\n{repr((user or '')[:300])}")
        imgs = rec.get("images") or [""]
        return {"query": mt.group(1), "title": mt.group(2), "image": imgs[0],
                "grade": grade_of(gold), "pid": rec.get("product_id") or ""}
    return {"query": rec["query"], "title": rec.get("product_title") or rec.get("title") or "",
            "image": rec.get("product_image") or (rec.get("images") or [""])[0],
            "grade": grade_of(rec.get("label")), "pid": rec.get("product_id") or ""}


def item_key(it):
    return f"{it['query']}\t{it['pid'] or it['title']}"


def load_image(path, root):
    from PIL import Image
    blank = Image.new("RGB", (224, 224), color=(255, 255, 255))   # 与学生侧缺图兜底一致
    if not path:
        return blank, False
    p = path if os.path.isabs(path) else os.path.join(root, path)
    if not os.path.exists(p):
        return blank, False
    try:
        return Image.open(p).convert("RGB"), True
    except Exception:
        return blank, False


def cap_pixels(img, max_pixels):
    """按原比例缩到 max_pixels 像素以内；max_pixels<=0 或本来就不超时原样返回。"""
    w, h = img.size
    if max_pixels <= 0 or w * h <= max_pixels:
        return img
    s = math.sqrt(max_pixels / (w * h))
    from PIL import Image
    return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC)


def decode_prefix(s):
    """命令行里的 \\n、\\t 转成真字符；前缀只允许 ASCII。"""
    if not s:
        return ""
    if not s.isascii():
        die(f"--answer-prefix 只支持 ASCII：{s!r}")
    return s.encode("ascii").decode("unicode_escape")


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------- 汇总
def summarize(rows, student_path=None):
    n = len(rows)
    if n == 0:
        die("结果文件是空的。")
    ok = [r for r in rows if r["grade"] in GRADES]
    M = {g: Counter() for g in GRADES}
    for r in ok:
        M[r["grade"]][r["pred_grade"]] += 1
    acc = sum(M[g][g] for g in GRADES) / max(len(ok), 1)
    log("\n" + "=" * 72)
    log(f"教师：{rows[0].get('model', '?')}")
    log(f"件数 {n}（有 ESCI 标签 {len(ok)}）   缺图 {sum(1 for r in rows if not r['img_ok'])}")
    log(f"ESCI 四类准确率（区间质量 argmax）  {acc:.4f}   SE≈{math.sqrt(acc * (1 - acc) / max(len(ok), 1)):.4f}")
    log("混淆矩阵（行=ESCI，列=教师）      E     S     C     I   召回")
    for g in GRADES:
        tot = sum(M[g].values())
        log(f"   {g}                          " + " ".join(f"{M[g][h]:5d}" for h in GRADES)
            + f"   {M[g][g] / tot if tot else 0:.3f}")
    log("各 ESCI 等级的平均期望分（应 E > S > C > I）：")
    by = defaultdict(list)
    for r in ok:
        by[r["grade"]].append(r["score"])
    log("   " + "   ".join(f"{g} {sum(v) / len(v):.2f}(n={len(v)})" for g, v in
                           ((g, by[g]) for g in GRADES) if v))
    dm = sorted(r["digit_mass"] for r in rows)
    log(f"数字质量 digit_mass  中位 {dm[n // 2]:.4f}   最小 {dm[0]:.4f}   <0.9 的件数 {sum(1 for x in dm if x < 0.9)}")
    if dm[n // 2] < 0.9:
        log("  ⚠ [闸门三] 中位 < 0.9：模型在答案位置不太想答数字，期望分不可信。先看首条 prompt 和原始输出。")
    hist = Counter(r["argmax_digit"] for r in rows)
    log("最高概率数字分布  " + " ".join(f"{d}:{hist[d]}" for d in range(10)))
    secs = [r["sec"] for r in rows if r.get("sec")]
    if secs:
        log(f"速度  中位 {sorted(secs)[len(secs) // 2]:.2f} 秒/件")

    if student_path:
        st = json.load(open(student_path, encoding="utf-8"))
        if isinstance(st, dict):
            st = st.get("rows") or st.get("posteriors") or []
        sidx = {int(s["idx"]): s for s in st}
        both = t_only = s_only = neither = miss = bad = 0
        for r in ok:
            s = sidx.get(int(r["idx"]))
            if s is None:
                miss += 1
                continue
            if grade_of(s.get("gold")) != r["grade"]:
                bad += 1
                continue
            t_ok = r["pred_grade"] == r["grade"]
            s_ok = grade_of(s.get("pred")) == r["grade"]
            both += t_ok and s_ok
            t_only += t_ok and not s_ok
            s_only += s_ok and not t_ok
            neither += (not t_ok) and (not s_ok)
        m = both + t_only + s_only + neither
        log("\n[同一批件 · 教师 vs 学生，配对]")
        if bad or miss:
            log(f"  ⚠ 对不上的 {miss} 件、标签不一致的 {bad} 件——学生结果不是在同一个子集文件上跑的？")
        if m:
            z = (t_only - s_only) / math.sqrt(t_only + s_only) if (t_only + s_only) else 0.0
            log(f"  n={m}   教师 {(both + t_only) / m:.4f}   学生 {(both + s_only) / m:.4f}")
            log(f"  都对 {both}  只教师对 {t_only}  只学生对 {s_only}  都错 {neither}   z={z:+.2f}")
    log("=" * 72)
    return acc


def summarize_intragrade(rows, pairs_path=None, others=None):
    if not rows:
        die("结果文件是空的。")
    n = len(rows)
    log("\n" + "=" * 72)
    log(f"教师：{rows[0].get('model', '?')}   模式：档内打分   件数 {n}   缺图 {sum(1 for r in rows if not r['img_ok'])}")
    for g in ("E", "S"):
        sc = [r["score"] for r in rows if r["grade"] == g]
        if not sc:
            continue
        m = sum(sc) / len(sc)
        sd = math.sqrt(sum((x - m) ** 2 for x in sc) / len(sc))
        hist = Counter(r["argmax_digit"] for r in rows if r["grade"] == g)
        low = sum(1 for x in sc if x <= 2) / len(sc)
        log(f"  {g}：n={len(sc)}  平均 {m:.2f}  标准差 {sd:.2f}  期望分≤2（标注可疑）{low:.1%}")
        log("     最高概率数字  " + " ".join(f"{d}:{hist[d]}" for d in range(10)))
    dm = sorted(r["digit_mass"] for r in rows)
    log(f"  数字质量 中位 {dm[n // 2]:.4f}  最小 {dm[0]:.4f}  <0.9 的件数 {sum(1 for x in dm if x < 0.9)}")
    if dm[n // 2] < 0.9:
        log("  ⚠ [闸门三] 中位 < 0.9：模型在答案位置不太想答数字，期望分不可信。")
    secs = [r["sec"] for r in rows if r.get("sec")]
    if secs:
        log(f"  速度 中位 {sorted(secs)[len(secs) // 2]:.2f} 秒/件")

    if pairs_path:
        pairs = json.load(open(pairs_path, encoding="utf-8"))
        S = {r["key"]: r["score"] for r in rows}

        def delta(sc, p):
            ka, kb = f"{p['query']}\t{p['a']}", f"{p['query']}\t{p['b']}"
            return sc[ka] - sc[kb] if ka in sc and kb in sc else None

        d = [x for x in (delta(S, p) for p in pairs) if x is not None]
        ad = sorted(abs(x) for x in d)
        log(f"\n  [候选对 {len(pairs)}，两件都打过分的 {len(d)}]")
        if ad:
            q = lambda f: ad[min(len(ad) - 1, int(f * len(ad)))]
            log(f"  |分差| 分位数  25% {q(.25):.2f}  50% {q(.5):.2f}  75% {q(.75):.2f}  90% {q(.9):.2f}")
            log("  |分差| ≥ 阈值的比例  " + "  ".join(
                f"≥{t}: {sum(1 for x in ad if x >= t) / len(ad):.1%}" for t in (0.5, 1.0, 2.0)))
        for path in (others or []):
            orows = read_jsonl(path)
            O = {r["key"]: r["score"] for r in orows}
            name = orows[0].get("model", path) if orows else path
            both = [(delta(S, p), delta(O, p)) for p in pairs]
            both = [(x, y) for x, y in both if x is not None and y is not None and x != 0 and y != 0]
            if not both:
                log(f"  与 {name}：没有共同打分的对")
                continue
            agree = sum(1 for x, y in both if (x > 0) == (y > 0)) / len(both)
            strong = [(x, y) for x, y in both if abs(x) >= 1.0 and abs(y) >= 1.0]
            ag2 = sum(1 for x, y in strong if (x > 0) == (y > 0)) / len(strong) if strong else float("nan")
            log(f"  与 {name}：方向一致率 {agree:.3f}（n={len(both)}，τ≈{2 * agree - 1:+.3f}）"
                f"   两边 |分差|≥1 的对上 {ag2:.3f}（n={len(strong)}）")
    log("=" * 72)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="教师逐件打分（0–9 期望分）")
    ap.add_argument("--model", help="教师模型目录")
    ap.add_argument("--data", required=True, help="原始行或 SFT 行的 json 列表")
    ap.add_argument("--out", required=True, help="输出 jsonl（断点续跑：已有的 key 跳过）")
    ap.add_argument("--per-class", type=int, default=0, help="每个 ESCI 等级抽几件（seed 0）；0=全部")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 件（冒烟）")
    ap.add_argument("--subset-out", default=None, help="把抽到的记录按原格式写出，给学生评测用同一批件")
    ap.add_argument("--image_root", default=".")
    ap.add_argument("--summary-only", action="store_true", help="不加载模型，只汇总 --out")
    ap.add_argument("--student-posteriors", default=None, help="学生 score_posteriors.json（同一子集文件上跑的）")
    ap.add_argument("--mode", choices=["intragrade", "esci"], default="intragrade")
    ap.add_argument("--pairs", default=None, help="档内模式：候选对文件，汇总时算分差分布")
    ap.add_argument("--others", nargs="*", default=None, help="档内模式：其他教师的 jsonl，算两两方向一致率")
    ap.add_argument("--answer-prefix", default="", help="接在对话模板末尾的答案前缀，支持 \\n 转义；默认空")
    ap.add_argument("--max-pixels", type=int, default=0, help="送进 processor 前把图缩到这个像素数以内；0=不缩")
    args = ap.parse_args()

    raw = json.load(open(args.data, encoding="utf-8"))
    if isinstance(raw, dict) and "data" in raw:
        raw = raw["data"]
    items = [normalize(r, i) for i, r in enumerate(raw)]
    picked = list(range(len(items)))
    if args.per_class:
        rng = random.Random(0)
        by = defaultdict(list)
        for i, it in enumerate(items):
            by[it["grade"]].append(i)
        picked = []
        for g in GRADES:
            pool = by.get(g, [])
            picked += rng.sample(pool, min(args.per_class, len(pool)))
        picked.sort()
    if args.mode == "intragrade":
        skipped = sum(1 for i in picked if items[i]["grade"] not in INTRA_PROMPTS)
        picked = [i for i in picked if items[i]["grade"] in INTRA_PROMPTS]
        if skipped:
            log(f"档内模式只打 E / S：跳过其他等级 {skipped} 件")
    if args.limit:
        picked = picked[: args.limit]
    log(f"数据 {args.data}：{len(items)} 条 → 本次 {len(picked)} 件  "
        f"等级分布 {dict(Counter(items[i]['grade'] for i in picked))}")
    if args.subset_out:
        json.dump([raw[i] for i in picked], open(args.subset_out, "w", encoding="utf-8"), ensure_ascii=False)
        log(f"子集已写出：{args.subset_out}（{len(picked)} 条，idx 与本脚本输出一一对应）")

    def final_summary():
        if args.mode == "intragrade":
            summarize_intragrade(read_jsonl(args.out), args.pairs, args.others)
        else:
            summarize(read_jsonl(args.out), args.student_posteriors)

    if args.summary_only:
        final_summary()
        return
    if not args.model:
        die("没给 --model。")

    prefix = decode_prefix(args.answer_prefix)
    if prefix or args.max_pixels:
        log(f"答案前缀 {prefix!r}   像素上限 {args.max_pixels or '不设'}")
    done = {r["key"] for r in read_jsonl(args.out)}
    todo = [(k, i) for k, i in enumerate(picked) if item_key(items[i]) not in done]
    log(f"已完成 {len(done)}，待打 {len(todo)}")

    os.environ.setdefault("QWEN_VL_ATTN_IMPL", ATTN_IMPL)
    import torch
    import transformers
    from transformers import AutoProcessor

    log(f"加载 processor：{args.model}")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True, max_pixels=MAX_PIXELS)
    tk = processor.tokenizer

    # ---- 闸门一：数字 0–9 各是单 token 且互异
    digit_ids = []
    for d in range(10):
        ids = tk.encode(str(d), add_special_tokens=False)
        if len(ids) != 1:
            die(f"数字 {d} 编成了 {ids}，不是单 token，这套读法在该 tokenizer 上不成立。")
        digit_ids.append(ids[0])
    if len(set(digit_ids)) != 10:
        die(f"数字 token 不互异：{digit_ids}")
    log(f"[闸门一] 数字 0–9 token = {digit_ids}  ✓")

    log("加载模型 …")
    model, t0 = None, time.time()
    for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(args.model, dtype="auto", device_map="cuda:0",
                                        attn_implementation=ATTN_IMPL, trust_remote_code=True)
            log(f"  用 {cls_name} 加载成功，{time.time() - t0:.0f}s；"
                f"显存 {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
            break
        except Exception as e:
            log(f"  {cls_name} 失败：{type(e).__name__}: {str(e)[:300]}")
    if model is None:
        die("加载不了，把上面的报错贴回来。")
    qcfg = getattr(model.config, "quantization_config", None)
    log(f"  quantization_config: {qcfg if qcfg is None else getattr(qcfg, 'quant_method', qcfg)}")
    model.eval()
    ids_t = torch.tensor(digit_ids, device=model.device)
    model_name = os.path.basename(os.path.normpath(args.model))

    fout = open(args.out, "a", encoding="utf-8")
    t_start = time.time()
    for n_done, (k, i) in enumerate(todo):
        it = items[i]
        img, img_ok = load_image(it["image"], args.image_root)
        orig_size = img.size
        img = cap_pixels(img, args.max_pixels)
        tmpl = INTRA_PROMPTS[it["grade"]] if args.mode == "intragrade" else PROMPT
        text_prompt = tmpl.format(query=it["query"], title=it["title"])
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text_prompt}]}]
        raw = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)
        if n_done == 0 and "qwen" in model_name.lower() and not raw.endswith("</think>\n\n"):
            die("Qwen 系教师的 prompt 没以 </think>\\n\\n 结尾：思考没关掉，读到的不是答案位置。")
        text = raw + prefix
        if n_done == 0:
            log("\n" + "=" * 72)
            log("[闸门二] 首条 prompt 末尾 300 字（repr，含答案前缀）：")
            log(repr(text)[-300:])
            log("=" * 72 + "\n")
        inputs = processor(text=[text], images=[img], return_tensors="pt")
        inputs = {kk: (v.to(model.device) if hasattr(v, "to") else v) for kk, v in inputs.items()}
        ts = time.time()
        with torch.no_grad():
            last = model(**inputs).logits[0, -1, :].float()
        if n_done == 0:
            pr, ix = torch.topk(torch.softmax(last, dim=-1), 5)
            grid = inputs.get("image_grid_thw")
            log(f"[诊断] 首件 原图 {orig_size} → 送入 {img.size}   输入 {inputs['input_ids'].shape[-1]} token"
                f"   image_grid_thw {grid.tolist() if hasattr(grid, 'tolist') else grid}")
            log("[诊断] 答案位置 top-5  " + "  ".join(f"{tk.decode([int(i)])!r}:{float(p):.3f}"
                                               for p, i in zip(pr, ix)))
        lp_full = torch.log_softmax(last, dim=-1)[ids_t]
        digit_mass = float(lp_full.exp().sum())
        p10 = torch.softmax(last[ids_t], dim=-1).tolist()
        score = sum(d * p for d, p in enumerate(p10))
        gm = {g: sum(p10[d] for d in range(10) if DIGIT_GRADE[d] == g) for g in GRADES}
        row = {
            "idx": k, "key": item_key(it), "query": it["query"], "pid": it["pid"],
            "grade": it["grade"], "p10": [round(x, 6) for x in p10], "score": round(score, 4),
            "grade_mass": {g: round(v, 6) for g, v in gm.items()},
            "pred_grade": max(gm, key=gm.get), "argmax_digit": max(range(10), key=lambda d: p10[d]),
            "digit_mass": round(digit_mass, 6), "img_ok": img_ok, "sec": round(time.time() - ts, 3),
            "model": model_name, "mode": args.mode,
        }
        if prefix:
            row["answer_prefix"] = prefix
        if args.max_pixels:
            row["max_pixels"] = args.max_pixels
        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()
        if (n_done + 1) % 50 == 0 or n_done + 1 == len(todo):
            el = time.time() - t_start
            log(f"  {n_done + 1}/{len(todo)}   {el:.0f}s   eta {el / (n_done + 1) * (len(todo) - n_done - 1):.0f}s")
    fout.close()
    final_summary()


if __name__ == "__main__":
    main()

USAGE = r"""
# 档内模式（主线）：先造候选，再打分
python data/build_intragrade_candidates.py --src ./data/reduced_20k/val.json --out ./data/intragrade/val
QWEN_VL_ATTN_IMPL=sdpa python -u data/teacher_score.py --mode intragrade --model /root/autodl-tmp/models/Qwen3.5-9B \
    --data ./data/intragrade/val_items.json --pairs ./data/intragrade/val_pairs.json --out outputs/teacher/intra_val_qwen35_9b.jsonl
# 第二个教师打完后，算两两方向一致率
python data/teacher_score.py --mode intragrade --data ./data/intragrade/val_items.json --summary-only \
    --pairs ./data/intragrade/val_pairs.json --out outputs/teacher/intra_val_qwen35_9b.jsonl \
    --others outputs/teacher/intra_val_glm46v_flash.jsonl
"""
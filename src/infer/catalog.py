"""
商品库与候选召回（召回层，不用模型）
====================================
模型不会检索。它学的是「给定 (搜索词, 商品图, 商品标题) → 相关性」，是个打分器，
不是搜索引擎。所以「输入一个词 → 出一页商品」在工程上分两层：

    搜索词 ──► ① 召回：BM25 从商品库捞 N 件候选          ← 本文件，毫秒级
                    │
                    └─► ② 精排：CS 分档，J 档内排序       ← pipeline.py + engine.py

真实电商搜索也是这么分层的，本项目的两个模型都坐在精排那一层。

商品库：data/valid_data.json（第二课的产物，只收录了本地有图的记录），按 product_id 去重。

候选两个来源，合并使用：
  · 种子候选：数据集里这个 query 自己的商品，带人工标注的等级（前端可以显示「判对没有」）
  · BM25 补足：在全库标题上取 Top-N，没有标注

演示 query：从 data/test.json 里挑。测试集按 query 划分，训练时一个都没见过，
拿来演示才说得过去。在测试集里再按第六、七课的评测结果挑「判得准的」：
  · CS：首屏那几件带标注的候选，评测里判错得越少越靠前（score_posteriors.json）
  · J ：第七课同档测试里这个词的对，两序合成判错得越少越靠前（pp3t_intra_J.json）
页面上的读数和评测逐条一致（口径自检），所以评测里判得准的词，页面上也判得准。
这是挑出来的好例子，不代表整体水平，整体水平看第六课 6.11、第七课 7.12。
评测文件不在（比如在笔记本上跑 MOCK）时，退回只看等级齐不齐。

用法：
  python src/infer/catalog.py --build                    # 建库（首次十几秒，之后走缓存）
  python src/infer/catalog.py --query "fire stick"       # 试召回，不用模型
  python src/infer/catalog.py --demo                     # 看自动挑出的演示 query
"""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.infer.common import DEFAULT_N, PARITY_FILES, normalize_label  # noqa: E402

DEFAULT_SOURCE = "data/valid_data.json"
DEFAULT_CACHE = "outputs/infer_cache/catalog.json"
SPLIT_FILES = {"train": "data/train.json", "val": "data/val.json", "test": "data/test.json"}
CACHE_VERSION = 2

# 停用词只挡最没信息量的一批。电商标题里 for / with 常常是关键修饰（case for iphone），
# 挡多了会伤召回，所以这张表刻意很短。
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "by", "is", "are",
    "it", "its", "this", "that", "from", "as", "be",
}
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _field(messages: list, field: str) -> str:
    """从 user 消息里按「字段名: 值」取一行。同 eval_classification.extract_field，
    那个文件会拉起 torch，这里不能 import，所以抄一份。"""
    pat = re.compile(rf"{re.escape(field)}:\s*(.+?)(?:\n|$)")
    for m in messages:
        c = m.get("content", "")
        if m.get("role") == "user" and isinstance(c, str):
            hit = pat.search(c)
            if hit:
                return hit.group(1).strip()
    return ""


def load_cls_eval(key: str = "cs") -> dict:
    """
    第六课分档评测的逐条结果，按 (query, 商品图路径) 索引：{(q, img): {"p", "pred", "gold"}}。
    score_posteriors.json 和 sft_test.json 逐条对齐（口径自检也是这么对的）。读不到返回空。
    """
    f = PARITY_FILES["cls"]
    try:
        data = json.loads((ROOT / f["data"]).read_text(encoding="utf-8"))
        ref = json.loads((ROOT / f[key]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return {}
    if len(data) != len(ref):
        print(f"  ⚠ {f[key]} 有 {len(ref)} 条，{f['data']} 有 {len(data)} 条，对不齐，不用", flush=True)
        return {}
    out = {}
    for rec, r in zip(data, ref):
        q = _field(rec.get("messages", []), "User query")
        img = (rec.get("images") or [""])[0]
        if q and img:
            out[(q, img)] = {"p": r["p"], "pred": r["pred"], "gold": r.get("gold")}
    return out


def load_rank_eval() -> dict:
    """第七课同档评测，按 query 汇总两序合成判对几对：{q: [对, 总]}。读不到返回空。"""
    f = PARITY_FILES["rank"]
    try:
        pairs = json.loads((ROOT / f["data"]).read_text(encoding="utf-8"))
        d = json.loads((ROOT / f["j"]).read_text(encoding="utf-8"))
        rows = list(d["results"].values())[0]["rows"]
    except (OSError, ValueError, KeyError, IndexError):
        return {}
    n = len(rows) // 2
    if n != len(pairs):
        return {}
    out = defaultdict(lambda: [0, 0])
    for i, s in enumerate(pairs):
        q = (s.get("meta") or {}).get("query")
        if not q:
            continue
        out[q][0] += (rows[i]["margin"] + rows[i + n]["margin"]) > 0   # 两序 margin 相加取符号
        out[q][1] += 1
    return dict(out)


def tokenize(text: str) -> list[str]:
    """小写 + 取字母数字串。本数据集是 ESCI 英文子集，中文 query 会整段丢掉。"""
    return [t for t in TOKEN_RE.findall((text or "").lower())
            if t not in STOPWORDS and len(t) > 1]


class Catalog:
    """商品库 + BM25 倒排索引。纯 Python，不导 torch。"""

    K1 = 1.5
    B = 0.75

    def __init__(self):
        self.products: list[dict] = []
        self.by_id: dict[str, int] = {}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.doc_len: list[int] = []
        self.avg_len = 1.0
        self.query_seeds: dict[str, list[dict]] = {}   # query -> [{product_id, label}]
        self.query_split: dict[str, str] = {}          # query -> train / val / test
        self.meta: dict = {}

    # ---------- 建库 ----------
    @classmethod
    def build(cls, source: str = DEFAULT_SOURCE, require_images: bool = True) -> "Catalog":
        src = ROOT / source
        if not src.exists():
            raise SystemExit(f"找不到 {src}。商品库来自第二课的 data/valid_data.json。")
        print(f"读 {source} ...", flush=True)
        records = json.loads(src.read_text(encoding="utf-8"))
        print(f"  {len(records)} 条记录", flush=True)

        self = cls()
        missing = 0
        for rec in records:
            pid = rec.get("product_id")
            title = rec.get("product_title") or ""
            img = rec.get("product_image") or ""
            query = (rec.get("query") or "").strip()
            if not pid or not title:
                continue
            if pid not in self.by_id:
                ok = bool(img) and (ROOT / img).exists()
                if require_images and not ok:
                    missing += 1
                    continue
                self.by_id[pid] = len(self.products)
                self.products.append({"product_id": pid, "product_title": title,
                                      "product_image": img, "image_ok": ok})
            if query:
                self.query_seeds.setdefault(query, []).append(
                    {"product_id": pid, "label": normalize_label(rec.get("label"))})

        # 同一 query 下的同一商品只留一条
        for q, seeds in list(self.query_seeds.items()):
            kept, seen = [], set()
            for s in seeds:
                if s["product_id"] in self.by_id and s["product_id"] not in seen:
                    seen.add(s["product_id"])
                    kept.append(s)
            if kept:
                self.query_seeds[q] = kept
            else:
                del self.query_seeds[q]

        # 每个 query 属于哪个划分（第二课按 query 划分，三份互不重叠）
        for split, f in SPLIT_FILES.items():
            p = ROOT / f
            if p.exists():
                for rec in json.loads(p.read_text(encoding="utf-8")):
                    q = (rec.get("query") or "").strip()
                    if q:
                        self.query_split[q] = split

        print(f"  收录商品 {len(self.products)} 个"
              + (f"（跳过 {missing} 个本地没有图的）" if missing else ""), flush=True)
        if not self.products:
            raise SystemExit("一个商品都没收录。data/images/ 是不是空的？")
        self._index()
        self.meta = {"version": CACHE_VERSION, "source": source,
                     "n_products": len(self.products), "n_queries": len(self.query_seeds),
                     "n_test_queries": sum(1 for q in self.query_seeds
                                           if self.query_split.get(q) == "test")}
        return self

    def _index(self):
        postings = defaultdict(list)
        self.doc_len = []
        for doc, p in enumerate(self.products):
            tf = Counter(tokenize(p["product_title"]))
            self.doc_len.append(sum(tf.values()) or 1)
            for tok, n in tf.items():
                postings[tok].append((doc, n))
        self.postings = dict(postings)
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        print(f"  倒排索引 {len(self.postings)} 个词，标题平均 {self.avg_len:.1f} 词", flush=True)

    # ---------- 缓存 ----------
    def save(self, path: str = DEFAULT_CACHE):
        p = ROOT / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "meta": self.meta, "products": self.products,
            "postings": {t: [x for pair in v for x in pair] for t, v in self.postings.items()},
            "doc_len": self.doc_len, "query_seeds": self.query_seeds,
            "query_split": self.query_split,
        }, ensure_ascii=False), encoding="utf-8")
        print(f"  缓存写入 {path}（{p.stat().st_size / 1e6:.1f} MB）", flush=True)

    @classmethod
    def load(cls, path: str = DEFAULT_CACHE):
        p = ROOT / path
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("meta", {}).get("version") != CACHE_VERSION:
            return None                      # 旧版缓存（没有划分信息），重建
        self = cls()
        self.meta, self.products = d["meta"], d["products"]
        self.by_id = {x["product_id"]: i for i, x in enumerate(self.products)}
        self.postings = {t: [(v[i], v[i + 1]) for i in range(0, len(v), 2)]
                         for t, v in d["postings"].items()}
        self.doc_len = d["doc_len"]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        self.query_seeds, self.query_split = d["query_seeds"], d["query_split"]
        return self

    @classmethod
    def get(cls, rebuild: bool = False) -> "Catalog":
        if not rebuild:
            cached = cls.load()
            if cached:
                return cached
        built = cls.build()
        built.save()
        return built

    # ---------- 召回 ----------
    def bm25(self, query: str, n: int = 30, exclude=None) -> list[dict]:
        terms = tokenize(query)
        if not terms or n <= 0:
            return []
        N = len(self.products)
        scores = defaultdict(float)
        for term in set(terms):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = math.log(1 + (N - len(plist) + 0.5) / (len(plist) + 0.5))
            for doc, tf in plist:
                dl = self.doc_len[doc]
                scores[doc] += idf * tf * (self.K1 + 1) / (
                    tf + self.K1 * (1 - self.B + self.B * dl / self.avg_len))
        exclude = exclude or set()
        out = []
        for doc, s in sorted(scores.items(), key=lambda kv: -kv[1]):
            if len(out) >= n:
                break
            p = self.products[doc]
            if p["product_id"] not in exclude:
                out.append({**p, "recall_score": round(s, 3), "source": "bm25", "gold": None})
        return out

    def candidates(self, query: str, n: int = 12) -> tuple[list[dict], dict]:
        """先放数据集里这个 query 自己的商品（带标注），再用 BM25 补到 n 件。"""
        q = query.strip()
        seeds_raw = self.query_seeds.get(q) or self.query_seeds.get(q.lower()) or []
        seeds = []
        for s in seeds_raw[:n]:
            i = self.by_id.get(s["product_id"])
            if i is not None:
                seeds.append({**self.products[i], "recall_score": None,
                              "source": "dataset", "gold": s.get("label")})
        filled = self.bm25(q, n=n - len(seeds), exclude={s["product_id"] for s in seeds})
        split = self.query_split.get(q) or self.query_split.get(q.lower())
        info = {"n_seed": len(seeds), "n_bm25": len(filled), "split": split}
        return seeds + filled, info

    def demo_queries(self, n: int = 6, n_show: int = DEFAULT_N, min_judged: int = 6) -> list[dict]:
        """
        从测试集挑演示 query，按评测结果把判得准的排前面。
        n_show：首屏实际放几件数据集候选（和 candidates 的 n 一致），只按这几件算准不准。
        """
        if not hasattr(self, "_eval"):
            self._eval = (load_cls_eval("cs"), load_rank_eval())
        cls_ev, rank_ev = self._eval
        picks = []
        for q, seeds in self.query_seeds.items():
            if self.query_split.get(q) != "test":
                continue
            shown = seeds[:n_show]
            grades = Counter(s["label"] for s in shown if s.get("label"))
            # E 至少两件，档内排序才有东西可排；至少两个等级，页面上才分得出档
            if grades.get("Exact", 0) < 2 or len(grades) < 2:
                continue
            item = {"query": q, "n": len(seeds), "grades": dict(grades)}
            if cls_ev:
                judged = [cls_ev.get((q, self.products[self.by_id[s["product_id"]]]["product_image"]))
                          for s in shown]
                judged = [r for r in judged if r]
                if len(judged) < min_judged:
                    continue
                right = sum(r["pred"] == r["gold"] for r in judged)
                jr = rank_ev.get(q, [0, 0])
                item["cs"] = [right, len(judged)]
                item["j"] = jr if jr[1] else None
                # CS 判错少的在前；再看 J 判错少；再看评测过的件数多；最后看等级齐不齐
                key = (len(judged) - right, jr[1] - jr[0], -len(judged), -jr[1], -len(grades), q)
            else:
                key = (0, 0, 0, 0, -len(grades), -min(grades.get("Exact", 0), 6), -len(seeds), q)
            picks.append((key, item))
        picks.sort(key=lambda x: x[0])
        return [it for _, it in picks[:n]]

    def suggest(self, prefix: str, n: int = 8) -> list[dict]:
        p = (prefix or "").strip().lower()
        if not p:
            return []
        pre, sub = [], []
        for q, seeds in self.query_seeds.items():
            ql = q.lower()
            if ql.startswith(p):
                pre.append((q, len(seeds)))
            elif p in ql:
                sub.append((q, len(seeds)))
            if len(pre) >= n * 4:
                break
        pick = sorted(pre, key=lambda x: -x[1])[:n]
        if len(pick) < n:
            pick += sorted(sub, key=lambda x: -x[1])[:n - len(pick)]
        return [{"query": q, "n": c, "split": self.query_split.get(q)} for q, c in pick]


def main():
    ap = argparse.ArgumentParser(description="商品库与候选召回（不用模型）")
    ap.add_argument("--build", action="store_true", help="重建缓存")
    ap.add_argument("--query", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--demo", action="store_true", help="列出自动挑出的演示 query")
    args = ap.parse_args()

    cat = Catalog.get(rebuild=args.build)
    m = cat.meta
    print(f"\n商品库 {m['n_products']} 个商品；带标注的 query {m['n_queries']} 个，"
          f"其中测试集 {m['n_test_queries']} 个")
    if args.demo:
        demo = cat.demo_queries(10)
        print("演示 query（" + ("按评测挑：CS 判对/评测过的件数，J 两序判对/对数）"
                             if demo and "cs" in demo[0] else "评测文件不在，只按等级挑）"))
        for d in demo:
            ev = (f"  CS {d['cs'][0]}/{d['cs'][1]}" + (f"  J {d['j'][0]}/{d['j'][1]}" if d.get("j") else "")
                  if "cs" in d else "")
            print(f"  {d['query']:<40} {d['n']:>3} 件{ev}  {d['grades']}")
    if args.query:
        cands, info = cat.candidates(args.query, args.n)
        print(f"\nquery: {args.query!r}  划分={info['split'] or '不在数据集'}  "
              f"数据集 {info['n_seed']} 件 + BM25 {info['n_bm25']} 件\n")
        for i, c in enumerate(cands, 1):
            tag = "数据集" if c["source"] == "dataset" else f"BM25 {c['recall_score']}"
            gold = f"  [标注 {c['gold']}]" if c["gold"] else ""
            print(f"{i:2}. [{tag:>10}] {c['product_title'][:76]}{gold}")
        print("\n这一步只有关键词匹配，还没有经过模型。")


if __name__ == "__main__":
    main()
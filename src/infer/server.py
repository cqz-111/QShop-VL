"""
演示服务（只用 Python 标准库）
=============================
一个页面、四个接口：

    /                  搜索页：CS 分档 + J 档内排序
    /api/health        模式、模型、商品库规模、口径自检结果
    /api/demo          演示 query（测试集里按评测结果挑的、判得准的）
    /api/suggest?q=    搜索词补全
    /api/search?q=     流式推送一页结果（SSE）
    /img/<路径>        商品图，只放行 data/ 下的文件

为什么用标准库：不新增任何依赖，装好第一课的环境就能起；无卡机器上用 MOCK 也能完整跑通。
单卡推理本来就是串行的（engine 里有一把锁），并发需求只有「一边推结果一边加载图片」，
ThreadingHTTPServer 足够。

为什么用 SSE（流式推送）：一页结果要十几次分类前向、几十次 A/B 前向，全部算完再返回，
用户要对着空白页等十几秒。SSE 让分好一件就显示一件，排完一档就重排一档。

用法：
  python src/infer/server.py --mock                          # 无卡，看界面
  python src/infer/server.py --parity 20 --parity-ab 10      # 上卡，先自检再开服务
"""
import argparse
import json
import mimetypes
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.infer import pipeline as pl                                   # noqa: E402
from src.infer.catalog import Catalog                                  # noqa: E402
from src.infer.common import (BASE_DIR, DEFAULT_K, DEFAULT_N, LABEL_CN,  # noqa: E402
                              MODELS, PIPELINES)

WEB = ROOT / "web"
DATA = (ROOT / "data").resolve()
STATE = {"engine": None, "catalog": None, "parity": None, "started": time.time()}


class ClientGone(Exception):
    """浏览器关了页面或换了搜索词。停掉这一页的计算，别让 GPU 白跑。"""


class Handler(BaseHTTPRequestHandler):
    server_version = "QShopVL/1.0"

    def log_message(self, fmt, *args):          # 图片请求太多，默认日志只留接口
        if not self.path.startswith("/img/"):
            sys.stderr.write("  %s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ---------- 小工具 ----------
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(),
                   "application/json; charset=utf-8")

    def _file(self, path: Path):
        if not path.is_file():
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def _sse_open(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")     # 让反向代理（AutoDL 的端口映射）别攒包
        self.send_header("Connection", "close")
        self.end_headers()

    def _sse(self, event: str, data):
        msg = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        try:
            self.wfile.write(msg.encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            raise ClientGone()

    # ---------- 路由 ----------
    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._file(WEB / "index.html")
            if u.path.startswith("/img/"):
                return self._img(unquote(u.path[len("/img/"):]))
            if u.path == "/api/health":
                return self._json(health())
            if u.path == "/api/demo":
                return self._json(STATE["catalog"].demo_queries(6))
            if u.path == "/api/suggest":
                return self._json(STATE["catalog"].suggest(q.get("q", "")))
            if u.path == "/api/search":
                return self._stream(q)
            self._send(404, b"not found", "text/plain")
        except ClientGone:
            pass

    def _img(self, rel: str):
        p = (ROOT / rel).resolve()
        if not str(p).startswith(str(DATA)):            # 只放行 data/ 下的文件
            return self._send(403, b"forbidden", "text/plain")
        self._file(p)

    def _stream(self, q: dict):
        query = (q.get("q") or "").strip()
        n = max(2, min(int(q.get("n", DEFAULT_N)), 40))
        k = max(2, min(int(q.get("k", DEFAULT_K)), 8))
        self._sse_open()
        if not query:
            return self._sse("error", {"msg": "搜索词是空的"})
        cands, info = STATE["catalog"].candidates(query, n)
        self._sse("recall", {"query": query, "info": info,
                             "items": [pl.slim(c) for c in cands]})
        if not cands:
            self._sse("done", {"side": "main", "page": [], "hidden": [],
                               "rank_stats": [], "timing": {}})
            return self._sse("end", {"seconds": 0})
        t0 = time.time()
        try:
            pl.run(STATE["engine"], query, cands, PIPELINES["main"], k=k,
                   emit=lambda ev, data: self._sse(ev, {**data, "side": "main"}))
            self._sse("end", {"seconds": round(time.time() - t0, 2)})
            print(f"  [搜索] {query!r} 候选 {len(cands)} 件"
                  f"  用时 {time.time() - t0:.1f}s", flush=True)
        except ClientGone:
            print(f"  [中断] {query!r} 浏览器已离开，停止计算", flush=True)
        except Exception as e:
            traceback.print_exc()
            self._sse("error", {"msg": f"{type(e).__name__}: {e}"})


def health() -> dict:
    eng, cat = STATE["engine"], STATE["catalog"]
    return {
        "mode": eng.mode,
        "base": BASE_DIR,
        "models": {k: {"name": v[0], "lesson": v[1]} for k, v in MODELS.items()},
        "pipelines": {k: list(v) for k, v in PIPELINES.items()},
        "labels_cn": LABEL_CN,
        "n_products": cat.meta["n_products"],
        "n_test_queries": cat.meta.get("n_test_queries"),
        "defaults": {"n": DEFAULT_N, "k": DEFAULT_K},
        "parity": STATE["parity"],
    }


def main():
    ap = argparse.ArgumentParser(description="QShop-VL 演示服务")
    ap.add_argument("--mock", action="store_true", help="不加载模型（无卡改界面用）")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=6006)        # AutoDL 自定义服务的默认端口
    ap.add_argument("--parity", type=int, default=0, help="开服务前分档自检的条数")
    ap.add_argument("--parity-ab", type=int, default=0, help="开服务前排序自检的对数")
    args = ap.parse_args()

    STATE["catalog"] = Catalog.get()
    if args.mock:
        from src.infer.mock import MockEngine
        STATE["engine"] = MockEngine().load()
    else:
        from src.infer.engine import InferEngine, run_parity
        STATE["engine"] = InferEngine().load()
        if args.parity or args.parity_ab:
            ok = run_parity(STATE["engine"], args.parity, args.parity_ab)
            STATE["parity"] = {"ok": ok, "n_cls": args.parity, "n_ab": args.parity_ab}
            if not ok:
                sys.exit("⛔ 口径自检没过：页面上的读数会和课件对不上，不开服务。")

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"\n服务已启动：http://{args.host}:{args.port}   搜索页 /"
          f"   （{'MOCK' if args.mock else 'GPU'}）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
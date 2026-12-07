"""
推理层公共定义（不导 torch）
===========================
engine.py 要导 torch（它要加载模型），mock.py 的意义在于不导 torch。
两边都要用的东西放在这里，mock.py 才能在没有 GPU 环境的机器上跑起来。

本文件管四件事：
  1. 标签与中文名
  2. 模型注册表：一个底座 + 两个 adapter，各自负责什么任务
  3. 首屏组装规则：E 在前，S 补位，C 排在最后，I 不展示
  4. 底座核对：adapter 只认训练时的底座，挂错不报错，只会静默出错

⚠ LABELS 是 src/eval/eval_classification_score.py 里同名常量的副本。
   import 那个文件会拉起 torch，mock 就没法用了，所以这里只能存一份。
   engine.py 在 import 时逐项核对这份副本，不一致直接在启动阶段报错。
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# ==================== 标签 ====================
LABELS = ["Exact", "Substitute", "Complement", "Irrelevant"]
LABEL_SCORE = {"Exact": 3, "Substitute": 2, "Complement": 1, "Irrelevant": 0}
LABEL_CN = {
    "Exact": "完全匹配",
    "Substitute": "可替代",
    "Complement": "配套件",
    "Irrelevant": "不相关",
}
# 数据集里的原始标签可能是 E/S/C/I 或小写，统一成四个标准名
_GOLD_MAP = {"e": "Exact", "s": "Substitute", "c": "Complement", "i": "Irrelevant",
             "exact": "Exact", "substitute": "Substitute",
             "complement": "Complement", "irrelevant": "Irrelevant"}


def normalize_label(x):
    if not x:
        return None
    return _GOLD_MAP.get(str(x).strip().lower())


# ==================== 模型注册表 ====================
# 第六课和第七课是并列的两条线：都从第五课合并好的 sft_merged_q35 出发，各训一个 adapter。
# 部署时同一个底座挂两个 adapter，分类用 CS，排序用 J（第八课总表是这样分工的依据）。
BASE_DIR = "outputs/merged/sft_merged_q35"

MODELS = {
    # key: (显示名, 负责的任务, adapter 目录；None 表示底座本身)
    "sft": ("SFT", "第五课", None),
    "cs":  ("分类 DPO（CS）", "第六课", "outputs/checkpoints/dpo_cls_q35_cost_trl/final_model"),
    "j":   ("排序 DPO（J）", "第七课", "outputs/checkpoints/dpo_rank_q35_J_3t/final_model"),
}

# 流水线：(分档用哪个模型, 档内排序用哪个模型)。搜索页只用 main 这一条。
# sft 不上页面，只在口径自检里用：关掉 adapter 的读数对得上第五课的评测，才说明底座没加载错。
PIPELINES = {
    "main": ("cs", "j"),
}

# 口径自检用的参照文件：前端上的读数必须和课件里的评测结果逐条一致
PARITY_FILES = {
    "cls": {
        "data": "data/reduced_20k/sft_test.json",
        "sft": "outputs/eval_results/sft_merged_q35__score/score_posteriors.json",
        "cs": "outputs/eval_results/dpo_cls_q35_cost_trl__score/score_posteriors.json",
    },
    "rank": {
        "data": "data/rank3t/intra_test_3t.json",
        "sft": "outputs/eval_results/pp3t_intra_sft.json",
        "j": "outputs/eval_results/pp3t_intra_J.json",
    },
}

# 演示参数
DEFAULT_N = 12        # 召回多少件
DEFAULT_K = 6         # 每一档最多排前 K 件：C(6,2)=15 对 × 正反两序 = 30 次前向


def abs_path(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ==================== 首屏组装 ====================
def assemble_page(zones: dict) -> tuple[list, list]:
    """
    zones: {标签: [商品, ...]}，每一档内部已经排好序。
    返回 (首屏列表, 被过滤的列表)。

    业务规则：E 放最前；E 不够，用 S 补；C 排在最后；I 一律不展示。
    """
    page = zones.get("Exact", []) + zones.get("Substitute", []) + zones.get("Complement", [])
    return page, zones.get("Irrelevant", [])


# ==================== 底座核对 ====================
def adapter_base(adapter_dir) -> str:
    """读 adapter_config.json 里记录的训练底座路径。"""
    cfg = abs_path(adapter_dir) / "adapter_config.json"
    if not cfg.exists():
        return ""
    return json.loads(cfg.read_text(encoding="utf-8")).get("base_model_name_or_path") or ""


def check_bases(base_dir: str = BASE_DIR, verbose: bool = True) -> list[str]:
    """
    逐个核对 adapter 训练时的底座是不是 base_dir。返回问题列表，空列表 = 全部通过。

    为什么必须查：LoRA 学的是相对底座的增量。CS→J（dpo_rank_q35_CSJ_3t）是在
    cs_merged_q35 上训的，把它挂到 sft_merged_q35 上，加载不报错、前向不报错，
    只是读数全错。比较的是目录名：训练时用相对路径还是绝对路径都能对上。
    """
    problems = []
    want = Path(base_dir).name
    for key, (name, _, sub) in MODELS.items():
        if sub is None:
            continue
        p = abs_path(sub)
        if not (p / "adapter_config.json").exists():
            problems.append(f"{key}: 找不到 {sub}/adapter_config.json")
            continue
        got = adapter_base(sub)
        ok = Path(got.rstrip("/")).name == want
        if verbose:
            print(f"  {'✓' if ok else '✗'} {key:<3} {name:<14} 训练底座 = {got or '（没写）'}")
        if not ok and os.environ.get("QSHOP_ALLOW_BASE_MISMATCH") != "1":
            problems.append(f"{key}: 训练底座是 {got!r}，不是 {want}")
    return problems
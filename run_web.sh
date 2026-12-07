#!/usr/bin/env bash
# ============================================================================
# QShop-VL 演示服务：搜索页（/）
# 放在项目根目录。按顺序做四件事，前一步不过就停：
#   ① 前置检查   页面、商品库来源、底座、两个 adapter、口径自检的参照文件
#   ② 底座核对   两个 adapter 训练时的底座必须是 sft_merged_q35（只读 json，秒级）
#   ③ 商品库     缓存不在才建；FORCE_BUILD=1 强制重建
#   ④ 开服务     加载模型 → 口径自检 → 自检通过才开端口
#
# 用法:
#   bash run_web.sh                    # 上卡，完整流程
#   MOCK=1 bash run_web.sh             # 无卡，不加载模型，只看界面
#   SKIP_PARITY=1 bash run_web.sh      # 跳过口径自检（调界面时用；录屏、演示前不要跳）
#   PORT=7860 bash run_web.sh          # 换端口（AutoDL 自定义服务默认 6006）
#   PARITY_N=50 PARITY_AB=20 bash run_web.sh
# ============================================================================
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

PORT="${PORT:-6006}"
MOCK="${MOCK:-0}"
SKIP_PARITY="${SKIP_PARITY:-0}"
FORCE_BUILD="${FORCE_BUILD:-0}"
PARITY_N="${PARITY_N:-20}"
PARITY_AB="${PARITY_AB:-10}"
BASE="outputs/merged/sft_merged_q35"
CS="outputs/checkpoints/dpo_cls_q35_cost_trl/final_model"
J="outputs/checkpoints/dpo_rank_q35_J_3t/final_model"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"     # 不设的话 libgomp 可能报错，torch 导入也慢
export QWEN_VL_ATTN_IMPL="${QWEN_VL_ATTN_IMPL:-sdpa}"

say() { printf '\n\033[1;33m▸ %s\033[0m\n' "$*"; }
ok()  { printf '  \033[0;32m✓\033[0m %s\n' "$*"; }
bad() { printf '  \033[0;31m✗\033[0m %s\n' "$*"; }
need() { if [ -e "$1" ]; then ok "$1"; else bad "缺 $1  —— $2"; FAIL=1; fi; }

FAIL=0
say "① 前置检查（$([ "$MOCK" = 1 ] && echo MOCK || echo GPU) 模式）"
need web/index.html        "第九课的页面文件没放到位"
need src/infer/server.py   "第九课的代码没放到位"
need data/valid_data.json  "商品库的来源，第二课的产物"
if [ "$MOCK" != 1 ]; then
  need "$BASE/config.json"           "第六课 6.4 合并的 SFT"
  need "$CS/adapter_config.json"     "第六课训出的分类 DPO"
  need "$J/adapter_config.json"      "第七课训出的排序 DPO"
  if [ "$SKIP_PARITY" != 1 ]; then
    need outputs/eval_results/dpo_cls_q35_cost_trl__score/score_posteriors.json "第六课 6.9 的评测结果"
    need outputs/eval_results/sft_merged_q35__score/score_posteriors.json       "第六课 6.6 的评测结果"
    need outputs/eval_results/pp3t_intra_J.json   "第七课 7.11 的评测结果"
    need outputs/eval_results/pp3t_intra_sft.json "第七课 7.11 的评测结果"
    need data/reduced_20k/sft_test.json           "第二课的产物"
    need data/rank3t/intra_test_3t.json           "第七课 7.9 的产物"
  fi
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total \
      --format=csv,noheader | sed 's/^/  GPU: /'
fi
[ "$FAIL" = 0 ] || { echo; echo "缺文件，先补齐再启动。"; exit 1; }

if [ "$MOCK" != 1 ]; then
  say "② 底座核对"
  python -c "import sys; sys.path.insert(0, '.')
from src.infer.common import check_bases
sys.exit(1 if check_bases() else 0)" || {
    echo "  adapter 和底座对不上。挂错底座不会报错，只会让读数静默出错，所以这里直接停。"; exit 1; }
fi

say "③ 商品库"
if [ "$FORCE_BUILD" = 1 ] || [ ! -f outputs/infer_cache/catalog.json ]; then
  python src/infer/catalog.py --build || exit 1
else
  ok "缓存已在 outputs/infer_cache/catalog.json（换了数据就加 FORCE_BUILD=1）"
fi
python src/infer/catalog.py --demo | sed -n '3,7p'     # 页面空状态会放前四个演示词

say "④ 开服务（端口 $PORT）"
ARGS=(--port "$PORT")
if [ "$MOCK" = 1 ]; then
  ARGS+=(--mock)
elif [ "$SKIP_PARITY" != 1 ]; then
  ARGS+=(--parity "$PARITY_N" --parity-ab "$PARITY_AB")
  echo "  加载模型后先做口径自检：分档 ${PARITY_N} 条 × 2 个模型，排序 ${PARITY_AB} 对 × 2 个模型"
else
  echo "  ⚠ 跳过了口径自检：页面上的读数还没证明和课件一致"
fi
exec python -u src/infer/server.py "${ARGS[@]}"
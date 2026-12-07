# QShop-VL · 电商搜索首屏相关性排序

基于 Qwen3.5-4B 的电商搜索相关性判断与同档内排序模型。
核心设计：**把业务代价的不对称性映射成模型优化目标**。

> 训练数据与模型权重未包含在本仓库，原因见「数据与权重」一节。
> 全部数据构造与评测脚本均已开源，可完整复现流程。

---

## 问题定义

电商搜索相关性需同时判断「商品图 + 搜索词 + 标题」的匹配档位（ESCI 四档），
并在同档内排序——**同档内顺序直接决定首屏体验**。

关键业务洞察：**不同错判的业务代价严重不对称。**
把不相关商品判为相关（污染首屏）远比把相关判为不相关更伤体验。
这个不对称性必须体现在训练目标里，而不是只追求整体准确率。

## 三阶段方案

```
Stage 1  SFT              LoRA 微调建立基线（2 万条标注样本）
Stage 2  分类 DPO         业务代价加权，压制高代价错判
Stage 3  排序 DPO         三位异构教师，档内比较
```

### Stage 1 · SFT 基线

2 万条标注样本 LoRA 微调（可训练参数 0.2721%）：

| 指标 | 基座 | SFT 后 |
| --- | --- | --- |
| 分类准确率 | 0.4641 | **0.7045** |
| Macro-F1 | 0.3499 | **0.6138** |
| 输出解析失败率 | 10.57% | **0** |

### Stage 2 · 业务代价映射为优化目标

本项目核心设计。从 SFT 错题构造「真实标签优于错判标签」偏好对，
**越不能犯的错抽得越多**——配额表见 `data/build_pairs_cls_cost.py` 的 `WRONG_LIMITS`：

```python
WRONG_LIMITS = {
    ("Irrelevant", "Substitute"): 450,   # 污染首屏，代价最高 → 抽最多
    ("Irrelevant", "Exact"):       350,
    ("Irrelevant", "Complement"):  250,
    ("Exact", "Irrelevant"):        80,   # 漏掉相关商品，代价较低 → 抽最少
    ...
}
```

另加约 1000 对锚点防止分布漂移。先合并 SFT 再挂 LoRA，确保参考模型是 SFT。

| 指标 | SFT | 分类 DPO 后 | 显著性 |
| --- | --- | --- | --- |
| Irrelevant Recall | 0.674 | **0.830** | z = +12.49 |
| 主结果污染率 | 0.0438 | **0.0273** | — |

### Stage 3 · 档内排序

引入三位异构 VLM 仅在档内打分，按「老师 × 等级」z-score 与方向一致性构造
**12958 对**偏好数据（A/B 对调消偏）。

| 指标 | SFT | 排序 DPO 后 | 显著性 |
| --- | --- | --- | --- |
| 同档严格准确率 | 0.652 | **0.910** | z = +9.52 |

### 推理架构：兼顾效果与单请求成本

```
BM25 召回 → 分类 adapter 分档 → 排序 adapter 档内比较 → 首屏出页
```

同底座双 adapter 只换指针，**显存只占一份并加锁防串台**。

## 目录结构

```
QShop-VL/
├── configs/
│   ├── train_sft.yaml            Stage 1 SFT 配置
│   └── trl/
│       ├── dpo_cls_cost.yaml     Stage 2 分类 DPO（业务代价加权）
│       ├── dpo_rank_base.yaml    Stage 3 排序 DPO 基线
│       └── dpo_rank_J_3t.yaml    Stage 3 三教师版
├── data/                         数据构造脚本（12 个，2421 行）
│   ├── build_reduced_dataset.py  从全量抽取 2 万条基线样本
│   ├── preprocess_sft.py         转 SFT 训练格式
│   ├── split_by_query.py         按 query 切分，避免同 query 跨集泄漏
│   ├── build_valid_data.py       构造验证集
│   ├── build_pairs_cls_cost.py   ★ 业务代价加权的分类偏好对
│   ├── build_intragrade_candidates.py  档内候选构造
│   ├── teacher_score.py          三位异构教师打分
│   ├── aggregate_teachers.py     教师结果聚合（z-score）
│   ├── make_rank_j.py            排序偏好对
│   ├── build_pairs_ranking.py    排序 DPO 数据（585 行）
│   └── check_*.py                数据校验
├── src/
│   ├── train/
│   │   ├── train_sft.py          SFT 训练
│   │   ├── train_dpo_trl_cls.py  分类 DPO
│   │   ├── train_dpo_trl.py      排序 DPO
│   │   └── trl_common.py         公共逻辑
│   ├── eval/
│   │   ├── eval_classification.py        四分类推理 + 指标
│   │   ├── eval_classification_score.py  打分式推理（产出四标签后验）
│   │   ├── business_metrics.py           ★ 8 项业务指标 + 配对检验
│   │   ├── eval_ranking.py               排序评测
│   │   └── strict_pair_states.py         严格配对状态分析
│   ├── model/
│   │   ├── load_qwen_vl.py       模型加载（含 GDN 内核开关）
│   │   └── merge_sft.py          SFT 合并（供 DPO 当参考模型）
│   └── infer/
│       ├── pipeline.py           四段推理流水线
│       ├── engine.py             双 adapter 引擎（加锁防串台）
│       ├── catalog.py            adapter 目录
│       ├── server.py             FastAPI 服务
│       └── mock.py               Mock 引擎（无 GPU 也能验证流程）
├── web/index.html                演示页面
├── run_web.sh                    启动推理服务
└── requirements.txt              依赖清单（含踩坑记录）
```

## 评测方法论

`src/eval/business_metrics.py` 做了两件常规脚本没有的事：

**1. 两种口径。** 测试集 E/S/C/I = 2000/2000/100/1000，不是自然分布，
而 Precision 和污染率都跟类别先验有关。
`--natural` 给一份自然分布数据，按类别比例对混淆矩阵的行重新加权再算一遍。
Recall 类指标两种口径相同。

**2. 配对检验。** 每一格都和 `--baseline` 在同一批题上比：
准确率用 McNemar；Irrelevant Recall 只在 gold = I 的题上做 McNemar。
不报 p 值的提升不可信。

> 注意：主结果污染率 + E/S 联合 Precision = 1，8 项里独立的量只有 7 个。

## 复现步骤

### 环境

平台前提：AutoDL base 镜像自带 Python / CUDA / PyTorch / torchvision。
`requirements.txt` 不写 torch 相关包，避免 pip 覆盖平台预置版本。

```bash
pip install -U -r requirements.txt

# causal-conv1d 需本地编译（pip 装不了）
which nvcc || export PATH=/usr/local/cuda/bin:$PATH
MAX_JOBS=8 TORCH_CUDA_ARCH_LIST="8.9" CAUSAL_CONV1D_FORCE_BUILD=TRUE \
  pip install causal-conv1d --no-build-isolation -v
python -c "import fla, causal_conv1d; print('GDN 快速内核 OK')"
```

### 训练

```bash
# Stage 1 SFT
QWEN_VL_ATTN_IMPL=sdpa python src/train/train_sft.py --config configs/train_sft.yaml

# 合并 SFT（TRL 1.9.1 无 ref_adapter_name，参考模型靠 disable_adapter() 取）
python src/model/merge_sft.py

# Stage 2 分类 DPO
QWEN_VL_ATTN_IMPL=sdpa python src/train/train_dpo_trl_cls.py \
  --config configs/trl/dpo_cls_cost.yaml

# Stage 3 排序 DPO
QWEN_VL_ATTN_IMPL=sdpa python src/train/train_dpo_trl.py \
  --config configs/trl/dpo_rank_J_3t.yaml
```

### 评测

```bash
# 打分式推理，产出四标签后验
python src/eval/eval_classification_score.py ...

# 业务指标 + 配对检验
python src/eval/business_metrics.py --baseline SFT \
  --run SFT=$R/sft_merged_q35__score/score_posteriors.json \
  --run CS=$R/dpo_cls_q35_cost_trl__score/score_posteriors.json \
  --out $R/cost_business_metrics.json
```

### 无 GPU 验证流程

```bash
python src/infer/mock.py   # Mock 引擎，验证四段流水线逻辑
```

## 数据与权重

**训练数据未包含**，原因：

1. 标签体系基于 Amazon 公开的 ESCI（Shopping Queries）数据集，
   原始数据有独立的许可条款，本仓库不二次分发。
2. 训练产物（adapter 权重、`optimizer.pt`）共约 2 GB，
   属于可复现的中间产物，上传无价值。

**如何获取**：

- ESCI 数据集：Amazon 官方发布，搜索「ESCI Shopping Queries dataset」即可找到下载入口
- 构造流程：本仓库 `data/` 下 12 个脚本覆盖从原始数据到三阶段训练数据的完整链路
  1. `build_reduced_dataset.py` 抽取 2 万条
  2. `preprocess_sft.py` 转 SFT 格式
  3. `split_by_query.py` 按 query 切分
  4. `build_pairs_cls_cost.py` 构造业务代价加权偏好对
  5. `teacher_score.py` + `aggregate_teachers.py` + `make_rank_j.py` 构造排序偏好对

## 关键工程决策记录

`requirements.txt` 与各配置文件注释中记录了完整的踩坑过程，包括：

- **为什么不用 FlashAttention-2**：Qwen3.5-4B 的 `head_dim=256`，
  FA2 的反向在 4090D 上跑不了，全项目统一 `QWEN_VL_ATTN_IMPL=sdpa`。
- **为什么 DPO 必须先合并 SFT**：TRL 1.9.1 没有 `ref_adapter_name`，
  LoRA 的参考模型只能靠 `disable_adapter()` 取，所以 base 必须指向合并模型。
- **为什么 `max_pixels` 全项目锁死 262144**：512×512，改了就和基座、各阶段不可比。
- **为什么 `transformers` 和 `trl` 必须同升同降**：只升其中一个会不兼容。
- **统计口径的坑**：`scipy` 缺失时配对 t 检验会静默退到正态近似，不报错但结果不可信。

## License

MIT

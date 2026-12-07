"""
TRL 线的公共件（第六、七课共用）
================================
三件事：
  1. 配置加载：顶层段名写错立刻报错，不静默丢弃。
  2. 合并基座核对：读 qshop_merge.json，确认底座确实是 SFT 合并出来的。
     这是 TRL 路线唯一能拦住"底座写成原始基座"的地方（6.13）。

prompt 渲染和 max_pixels 钉法都在 train_dpo_trl.py 里，因为它们要和 n_tok 一起量。
"""
import os
import json
import yaml

def load_config(path, allowed_sections=("model", "data", "training", "dpo", "grpo")):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    unknown = set(cfg) - set(allowed_sections)
    if unknown:
        raise ValueError(f"配置里有未知的顶层段：{sorted(unknown)}（{path}）")
    return cfg


def assert_merged_base(base_path, expect_sft=None):
    """确认 base_path 是 merge_sft.py 产出的合并模型。"""
    meta_path = os.path.join(base_path, "qshop_merge.json")
    if not os.path.exists(meta_path):
        raise RuntimeError(
            f"{base_path} 下没有 qshop_merge.json。\n"
            "TRL 版必须在合并模型上训练——参考模型靠 disable_adapter() 取得，\n"
            "底座是原始基座的话，reference 就变成了基座而不是 SFT（6.13）。\n"
            "先跑：QWEN_VL_ATTN_IMPL=sdpa python src/model/merge_sft.py"
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if expect_sft and os.path.abspath(expect_sft) != meta["sft_adapter_path"]:
        raise RuntimeError(
            f"合并来源对不上：合并模型来自 {meta['sft_adapter_path']}，"
            f"配置里写的是 {os.path.abspath(expect_sft)}"
        )
    print(f"[trl] 底座核对通过：合并自 {meta['sft_adapter_path']}，"
          f"翻转 {meta['flips']}/{meta['check_pairs']}")
    return meta


def write_base_marker(output_dir, base_path):
    """在 final_model 旁边留一张纸条：这个 adapter 挂在哪个底座上训的。"""
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "qshop_base.json"), "w", encoding="utf-8") as f:
        json.dump({"trained_on_base": os.path.abspath(base_path)}, f,
                  ensure_ascii=False, indent=2)
"""
Stage 2 分类 DPO · TRL 版（由第六课 train_dpo_trl.py 复制而来，排序线脚本不动）
==============================================================================
本脚本以仓库里跑通过的 train_dpo_ranking_trl.py（E4）为基础，去掉 cDPO / RPO，
回到 E1 的标准 DPO 形态，另加三道本课要的检查。

===== 与手写版的对应关系 =====
  手写版做的                    TRL 里对应的
  ----------------------------------------------------------------
  第二份冻结 SFT adapter 当 ref   先合并 SFT，再 disable_adapter()（1.9.1 已删 ref_adapter_name）
  关掉 208 处 dropout            DPOConfig.disable_dropout + LoRA 的 lora_dropout=0
  answer-only 掩码               TRL 自动只在 completion 上算 logp
  手搓的 u_c / u_r 分解          rewards/chosen ÷ (beta × n_tok)，见回调

===== 三处只有 TRL 会踩的口径 =====
  1. max_pixels 传不进去 —— TRL 自己调 processor，只能钉在对象上（pin_max_pixels）
  2. completion 必须是渲染后的完整助手轮，不是裸 "A" —— 否则 n_tok=1，beta 换算差 3 倍
  3. prompt 必须自己渲染并带 enable_thinking=False —— TRL 自己渲染不传这个参数，
     末尾少了 </think>，与评测口径不一致，而且不报错

===== 分类线（on-policy 错题 DPO）新增的三处，排序线行为不变 =====
  4. completion 可以不等长 —— 排序线 A/B 都是 3 个 token，分类标签不是（Exact 比 Substitute 短）。
     build_dataset 现在逐个量每种 completion 的 token 数；长度不一时 beta 不能按 ÷n_tok 换算，
     配置里必须直接写求和口径的 dpo.beta_sum，否则启动即报错。
  5. dpo.beta_sum —— 给了就直接当 TRL 的 beta 用，不做换算；不给就走原来的 beta_mean ÷ n_tok。
  6. dpo.loss_weights —— 可显式给 loss_type 列表的权重。S1 对照格用
     loss_type [sigmoid, sft] + loss_weights [0, 1]：同一个脚本、同一份数据、同样的前向，
     只把损失换成 chosen 上的交叉熵。

用法：
  QWEN_VL_ATTN_IMPL=sdpa python src/train/train_dpo_trl_cls.py --config configs/trl/dpo_cls_onpolicy_d1.yaml
  QWEN_VL_ATTN_IMPL=sdpa python src/train/train_dpo_trl_cls.py --config configs/trl/ctl_cls_onpolicy_s1.yaml
  冒烟：加 --smoke 64
"""
import os
import sys
import json
import math
import inspect
import argparse
import dataclasses

import torch
from datasets import Dataset, Sequence
from datasets import Image as HFImage
from transformers import TrainerCallback
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.model.load_qwen_vl import load_model_and_processor          # noqa: E402
from src.train.trl_common import (                                    # noqa: E402
    load_config, assert_merged_base, write_base_marker,
)


# ==================== 口径 1：把 max_pixels 钉在 processor 上 ====================
def pin_max_pixels(processor, max_pixels: int):
    """TRL 内部自己调 processor，max_pixels 传不进去，必须设在对象上。

    不钉的话图片按原分辨率展开：视觉 token 翻好几倍，max_length 被撑爆（6.19 坑⑥）；
    而把 max_length 调大就"好了"——训练用原图、评测用 512×512，口径分家且不报错。
    这里是直接赋值，不做 hasattr 检查：属性不存在时也要建出来。
    """
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        raise RuntimeError("processor 上没有 image_processor，钉不了 max_pixels")
    ip.max_pixels = max_pixels
    ip.size = {"longest_edge": max_pixels, "shortest_edge": 3136}
    print(f"[口径] max_pixels 已钉到 processor: {max_pixels}")


# ==================== 口径 2 / 3：数据集 ====================
def build_dataset(data_path, processor, max_pixels, limit=None):
    """偏好对 JSON → TRL DPO 的 standard 格式，并量出 completion 的 token 数。

    返回 (dataset, n_tok)。n_tok 决定 beta 的口径换算，**必须实测不能写死**。
    """
    pin_max_pixels(processor, max_pixels)

    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if limit:
        raw = raw[:limit]

    def render(prompt_text, n_img, answer=None):
        text = (prompt_text.replace("<image_a>", "")
                           .replace("<image_b>", "")
                           .replace("<image>", "").strip())
        content = [{"type": "image"} for _ in range(n_img)]
        if text:
            content.append({"type": "text", "text": text})
        msgs = [{"role": "user", "content": content}]
        head = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if answer is None:
            return head
        msgs.append({"role": "assistant", "content": answer})
        full = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        if not full.startswith(head):
            raise ValueError("[FATAL] 带答案的渲染不以 prompt 为前缀，completion 切分会错位")
        return full[len(head):]

    records = []
    for r in raw:
        imgs = r.get("images", [])
        records.append({
            "images": imgs,                       # 存路径，解码交给 datasets
            "prompt":   render(r["prompt"], len(imgs)),
            "chosen":   render(r["prompt"], len(imgs), r["chosen"]),
            "rejected": render(r["prompt"], len(imgs), r["rejected"]),
        })

    # —— 口径 3 的证据：enable_thinking 生效时 prompt 末尾有 </think>
    p0 = records[0]["prompt"]
    if "</think>" not in p0[-40:]:
        raise ValueError(f"[FATAL] prompt 末尾无 </think>，enable_thinking 没生效\n"
                         f"    末 60 字符: {p0[-60:]!r}")
    print(f"[口径] prompt 正确，末 24 字符: {p0[-24:]!r}")
    print(f"[口径] completion: chosen={records[0]['chosen']!r} "
          f"rejected={records[0]['rejected']!r}")

    # —— 口径 2 的证据：completion 是完整助手轮，不是裸 "A"
    #    逐个量每一种 completion（排序线只有 A/B 两种，分类线最多四种标签）
    tk = getattr(processor, "tokenizer", processor)
    uniq = {}
    for rec in records:
        for key in ("chosen", "rejected"):
            s = rec[key]
            if s not in uniq:
                uniq[s] = tk.encode(s, add_special_tokens=False)
    print(f"[口径] completion 共 {len(uniq)} 种：")
    for s, ids in sorted(uniq.items(), key=lambda kv: (len(kv[1]), kv[0])):
        print(f"         n={len(ids)}  {s!r}  ids={ids}")
    short = {s: len(ids) for s, ids in uniq.items() if len(ids) < 2}
    if short:
        raise ValueError(
            f"[FATAL] 这些 completion 不足 2 个 token：{short}。说明传的是裸答案而不是"
            "渲染后的助手轮，beta 换算会差 n 倍。")
    lens = {len(ids) for ids in uniq.values()}
    n_tok = lens.pop() if len(lens) == 1 else None
    if n_tok is not None:
        print(f"[口径] completion 等长 n={n_tok}（TRL 求和 = 手写版平均 × {n_tok}）")
    else:
        print("[口径] completion 不等长 → 不能按 ÷n_tok 换算 beta，配置里必须写 dpo.beta_sum")
    print(f"数据集 {len(records)} 对，每对 {len(records[0]['images'])} 图")

    ds = Dataset.from_list(records)
    # 10000 对 = 20000 张图，一次性读进内存会把 32GB 吃光，交给 datasets 按需解码
    return ds.cast_column("images", Sequence(HFImage())), n_tok


# ==================== u_c / u_r 分解回调（6.14 的原料）====================
def make_decomp_callback(beta_sum, n_tok):
    """把 TRL 的 rewards/* 换算回第六课的 u_c / u_r 口径。

    rewards/chosen = beta_sum × (logp_pol(chosen) − logp_ref(chosen)) = beta_sum × u_c(sum)
    u_c(mean) = rewards/chosen ÷ (beta_sum × n_tok) = rewards/chosen ÷ beta_mean
    分类线传 n_tok=1：completion 不等长，没有「平均口径」，u_c / u_r 按求和口径报。
    分类答案的差别几乎全在标签首 token 上，所以求和口径的 u ≈ 首 token 的 logp 变化。
    """
    class Decomp(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs or "rewards/chosen" not in logs:
                return
            uc = logs["rewards/chosen"] / (beta_sum * n_tok)
            ur = logs["rewards/rejected"] / (beta_sum * n_tok)
            print(f"[分解] step{state.global_step:<5d} u_c={uc:+7.3f}  u_r={ur:+8.3f}  "
                  f"margin={uc - ur:+7.3f}  "
                  f"acc={logs.get('rewards/accuracies', float('nan')):.3f}")
    return Decomp()


# ==================== DPOConfig 字段过滤 ====================
def build_dpo_config(desired: dict) -> DPOConfig:
    """按当前版本的 DPOConfig 签名过滤字段，一次把问题全报出来。

    TRL 版本间字段增删频繁：1.9.1 已删 rpo_alpha / ref_adapter_name / max_prompt_length。
      - 字段存在            → 照传
      - 不存在，值是不启用（None / 0 / False）→ 记一笔，跳过
      - 不存在，值是真配置  → 收集，**最后一次全部报出来**（静默丢会训出与配置不符的模型）
    """
    sig = {f.name for f in dataclasses.fields(DPOConfig)}
    sig |= set(inspect.signature(DPOConfig.__init__).parameters) - {"self"}
    kept, skipped, bad = {}, [], []
    for k, v in desired.items():
        if k in sig:
            kept[k] = v
        elif v is None or v is False or v == 0:
            skipped.append(k)
        else:
            toks = [t for t in k.split("_") if len(t) > 2]
            near = sorted(f for f in sig if any(t in f for t in toks))
            bad.append((k, v, near[:8]))
    if skipped:
        print(f"[TRL] 本版 DPOConfig 无此字段、值本就是不启用，已跳过: {skipped}")
    if bad:
        lines = [f"当前 TRL 的 DPOConfig 缺 {len(bad)} 个配置里给了真值的字段："]
        for k, v, near in bad:
            lines.append(f"  - `{k}` = {v!r}；名字相近的可用字段: {near or '（无）'}")
        lines.append("改配置后重来，不要让它被悄悄丢掉。")
        raise RuntimeError("\n".join(lines))
    return DPOConfig(**kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/trl/dpo_rank_e1.yaml")
    ap.add_argument("--smoke", type=int, default=0, help="只取前 N 条跑通流程")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg, dcfg, tcfg, pcfg = cfg["model"], cfg["data"], cfg["training"], cfg["dpo"]
    out_dir = tcfg["output_dir"] + ("_smoke" if args.smoke else "")
    os.makedirs(out_dir, exist_ok=True)

    # 底座必须是合并模型——这是唯一能拦住"写成原始基座"的地方（6.13）
    assert_merged_base(mcfg["base_model_path"], expect_sft=mcfg.get("sft_source"))

    model, processor = load_model_and_processor(
        model_path=mcfg["base_model_path"], use_lora=False,   # LoRA 交给 TRL 建
        device_map=mcfg.get("device_map", "auto"))

    # LoRA 从 SFT 的 adapter_config.json 现场抄，保证与起点同构
    src = mcfg.get("lora_from")
    acfg_path = os.path.join(src or "", "adapter_config.json")
    if not src or not os.path.isfile(acfg_path):
        raise RuntimeError(f"配置缺 model.lora_from 或文件不存在: {acfg_path}")
    a = json.load(open(acfg_path, encoding="utf-8"))
    tm = list(a.get("target_modules") or [])
    print(f"[LoRA] 抄自 {src}: r={a.get('r')} alpha={a.get('lora_alpha')} "
          f"target_modules={len(tm)} 个")
    peft_cfg = LoraConfig(
        r=a.get("r", 16), lora_alpha=a.get("lora_alpha", 32),
        lora_dropout=0.0,        # DPO 关 dropout（SFT 那份是 0.05）
        bias="none", task_type="CAUSAL_LM",
        target_modules=list(mcfg.get("lora_target_modules") or tm),   # 配置可覆盖（分类 DPO 用）
    )
    print(f"[LoRA] 实际挂载 target_modules = {sorted(peft_cfg.target_modules)}")
    print("[TRL] policy = 新建 LoRA；reference = disable_adapter() 露出的合并模型")

    ds, n_tok = build_dataset(dcfg["train_data_path"], processor,
                              dcfg.get("max_pixels", 262144),
                              limit=args.smoke or None)

    # beta 口径：
    #   dpo.beta_sum 给了 → 直接当 TRL 的 beta（分类线：completion 不等长，只能这么写）
    #   否则 dpo.beta_mean ÷ n_tok（排序线：A/B 等长，沿用第六课的换算）
    if pcfg.get("beta_sum") is not None:
        if pcfg.get("beta_mean") is not None:
            raise RuntimeError("dpo.beta_sum 与 dpo.beta_mean 只能写一个，否则不知道哪个生效")
        beta_sum = float(pcfg["beta_sum"])
        decomp_div = 1        # u_c / u_r 按求和口径报
        print(f"[口径] beta 直接用求和口径 {beta_sum:.5f}（配置 dpo.beta_sum，不做换算）")
    else:
        if n_tok is None:
            raise RuntimeError(
                "completion 不等长（分类标签 token 数不同），beta_mean ÷ n_tok 没有定义。\n"
                "在配置的 dpo 段改写 beta_sum: <求和口径的值>，删掉 beta_mean。")
        beta_mean = float(pcfg["beta_mean"])
        beta_sum = beta_mean / n_tok
        decomp_div = n_tok    # u_c / u_r 按平均口径报，和手写版对得上
        print(f"[口径] beta 平均口径 {beta_mean} → TRL 求和口径 {beta_sum:.5f}（÷{n_tok}）")

    alpha = float(pcfg.get("rpo_alpha") or 0.0)
    if pcfg.get("loss_weights") is not None:          # 显式写权重（S1 对照格走这里）
        loss_type = pcfg.get("loss_type")
        if not isinstance(loss_type, list):
            raise RuntimeError("写了 dpo.loss_weights，dpo.loss_type 就必须是等长列表")
        loss_weights = [float(w) for w in pcfg["loss_weights"]]
        if len(loss_weights) != len(loss_type):
            raise RuntimeError(f"loss_type {loss_type} 与 loss_weights {loss_weights} 不等长")
        if alpha:
            raise RuntimeError("rpo_alpha 与 loss_weights 只能写一个")
    elif alpha:      # 1.9.1 的 RPO 写法
        loss_type, loss_weights = ["sigmoid", "sft"], [1.0, alpha]
    else:
        loss_type, loss_weights = pcfg.get("loss_type", "sigmoid"), None
    print(f"[TRL] loss_type={loss_type}  loss_weights={loss_weights}")
    if isinstance(loss_type, list) and loss_weights is not None:
        w = dict(zip(loss_type, loss_weights))
        if w.get("sigmoid", 1.0) == 0.0 and w.get("sft", 0.0) > 0:
            print("[TRL] ⚠ 偏好项权重为 0：这一格是「同数据交叉熵」对照（S1），beta 不起作用")

    dpo_cfg = build_dpo_config(dict(
        output_dir=out_dir,
        beta=beta_sum,
        loss_type=loss_type,
        loss_weights=loss_weights,
        label_smoothing=float(pcfg.get("label_smoothing", 0.0)),
        disable_dropout=True,
        max_length=pcfg.get("max_length"),          # null = 不截断
        num_train_epochs=1 if args.smoke else tcfg["num_train_epochs"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        warmup_ratio=tcfg.get("warmup_ratio", 0.03),
        warmup_steps=int(tcfg.get("warmup_steps", 0)),      # >0 时覆盖 warmup_ratio
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
        lr_scheduler_type="cosine",
        gradient_checkpointing=tcfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        logging_steps=1 if args.smoke else tcfg.get("logging_steps", 10),
        save_strategy="no" if args.smoke else "steps",
        save_steps=tcfg.get("save_steps", 150),
        report_to=[],
        remove_unused_columns=False,                # images 列不能被丢掉
        dataloader_num_workers=tcfg.get("dataloader_workers", 2),
    ))

    trainer = DPOTrainer(
        model=model,
        ref_model=None,                 # PEFT + None ⇒ 用 disable_adapter() 取 reference
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=processor,
        peft_config=peft_cfg,           # 由 TRL 负责 wrap
        callbacks=[make_decomp_callback(beta_sum, decomp_div)],
    )

    print("\n可训练参数（应为 12,386,304 / 104 个 adapter）：")
    trainer.model.print_trainable_parameters()

    trainer.train()

    if args.smoke:
        print("\n✓ 冒烟通过：TRL 集成 / 多模态路径 / 合并底座 / 三处口径全部走通")
        return

    final = os.path.join(out_dir, "final_model")
    trainer.save_model(final)
    processor.save_pretrained(final)
    write_base_marker(final, mcfg["base_model_path"])
    print(f"完成，policy adapter 已存至: {final}")


if __name__ == "__main__":
    main()
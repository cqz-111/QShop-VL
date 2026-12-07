"""
模型加载模块：加载 Qwen3.5-4B 与 processor，按需挂 LoRA。

Qwen3.5-4B 的 32 层语言模型是 3:1 混合结构：8 层 full attention + 24 层 Gated DeltaNet
（线性注意力）。LoRA 除了挂 full attention 的 q/k/v/o 四个投影，还要挂 linear_attn.* 的
三个投影，否则 75% 的层一个 adapter 都没有。挂完应当正好 8×4 + 24×3 = 104 个 adapter；
lora_config 走默认值时这个数是硬闸门，对不上直接报错。

注意力实现由环境变量 QWEN_VL_ATTN_IMPL 决定，默认 sdpa（head_dim=256 时
FlashAttention-2 的反向在 4090D 上过不去）。支持 4bit QLoRA（可选）。
"""
import os

import torch
from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType

try:  # transformers 5.x 官方模型卡用的类
    from transformers import AutoModelForMultimodalLM as AutoVL
except ImportError:  # 旧版回退
    from transformers import AutoModelForImageTextToText as AutoVL

DEFAULT_MODEL_PATH = "/root/autodl-tmp/models/Qwen3.5-4B"

# ==================== 默认 LoRA 配置 ====================
_LORA_HPARAMS = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": TaskType.CAUSAL_LM,
}

# full attention 层：标准的四个投影
TARGETS_FULL_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]

# Gated DeltaNet（线性注意力）层：另挂三个投影。
#   "linear_attn." 前缀不能省——PEFT 按模块名尾部做字符串匹配。
#   in_proj_a / in_proj_b 是 2560->32 的小门控投影，挂 LoRA 收益可忽略，不加。
TARGETS_QWEN3_5 = TARGETS_FULL_ATTN + [
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
]

# 模块级默认配置，其他脚本可以直接 import
DEFAULT_LORA_CONFIG = {**_LORA_HPARAMS, "target_modules": list(TARGETS_QWEN3_5)}


def _load_config(model_path: str):
    return AutoConfig.from_pretrained(model_path, trust_remote_code=True)


def get_default_lora_config(model_path: str | None = None) -> dict:
    """返回默认 LoRA 配置的副本（每次都是新 dict，调用方改了不会污染默认值）。

    传了 model_path 就顺手核对一次基座类型：不是 qwen3_5 只提醒，target_modules 不变。
    """
    if model_path is not None:
        try:
            model_type = _load_config(model_path).model_type
            if model_type != "qwen3_5":
                print(f"  [warn] {model_path} 的 model_type={model_type}，"
                      f"本项目的 LoRA 配置是按 Qwen3.5-4B 定的")
        except Exception as exc:  # 路径不对时把原因打出来
            print(f"  [warn] 读不到 {model_path} 的 config：{exc}")
    return {**_LORA_HPARAMS, "target_modules": list(TARGETS_QWEN3_5)}


def expected_adapter_count(cfg) -> int:
    """按 config 的 layer_types 推出应该挂上多少个 LoRA adapter。"""
    text_cfg = getattr(cfg, "text_config", cfg)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:  # 全 full attention
        return getattr(text_cfg, "num_hidden_layers", 0) * len(TARGETS_FULL_ATTN)
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_linear = sum(1 for t in layer_types if t == "linear_attention")
    return n_full * 4 + n_linear * 3  # Qwen3.5-4B = 8*4 + 24*3 = 104


def count_lora_adapters(model) -> int:
    return sum(1 for name, _ in model.named_modules() if ".lora_A." in name)


def get_bnb_config(load_in_4bit: bool = False) -> BitsAndBytesConfig | None:
    """获取量化配置（可选 QLoRA）。"""
    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def get_attn_implementation() -> str:
    """默认 sdpa。export QWEN_VL_ATTN_IMPL=flash_attention_2 可切换。"""
    return os.environ.get("QWEN_VL_ATTN_IMPL", "sdpa")


def _report_gdn_fast_path(cfg) -> None:
    """GDN 快速内核缺失时是回退到慢速 torch 实现，把它变成启动日志里的一行。"""
    text_cfg = getattr(cfg, "text_config", cfg)
    if "linear_attention" not in (getattr(text_cfg, "layer_types", None) or []):
        return
    missing = []
    for mod in ("fla", "causal_conv1d"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(f"  GDN 快速内核: 缺 {', '.join(missing)} —— 走慢速 torch 实现（更慢更吃显存）")
    else:
        print("  GDN 快速内核: 就绪")


def load_model_and_processor(
    model_path: str = DEFAULT_MODEL_PATH,
    use_lora: bool = True,
    lora_config: dict | None = None,
    load_in_4bit: bool = False,
    device_map: str = "auto",
):
    """
    加载 Qwen VL 模型和处理器。
    Args:
        model_path: 模型路径或 HuggingFace 模型 ID
        use_lora: 是否使用 LoRA
        lora_config: LoRA 配置；None 则用默认配置，并开启 adapter 数量闸门
        load_in_4bit: 是否使用 4bit 量化（QLoRA）
        device_map: 设备映射策略
    Returns:
        (model, processor)
    """
    attn_implementation = get_attn_implementation()
    cfg = _load_config(model_path)

    print(f"正在加载模型: {model_path}")
    print(f"  LoRA: {use_lora}, 4bit: {load_in_4bit}")
    print(f"  attention implementation: {attn_implementation}")
    print(f"  model_type: {cfg.model_type}")
    _report_gdn_fast_path(cfg)

    head_dim = getattr(getattr(cfg, "text_config", cfg), "head_dim", 0)
    if attn_implementation == "flash_attention_2" and head_dim > 192:
        print(f"  [warn] head_dim={head_dim}：FA2 的反向需要 A100/H100 级共享内存，"
              f"这张卡训练会失败。推理可试，训练请用 sdpa。")

    bnb_config = get_bnb_config(load_in_4bit)

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    load_kwargs = dict(
        dtype=torch.bfloat16,          # transformers 5.x：torch_dtype= 已改名为 dtype=
        device_map=device_map,
        trust_remote_code=True,
        quantization_config=bnb_config,
        attn_implementation=attn_implementation,
    )
    if os.environ.get("QWEN_VL_USE_KERNELS") == "1":
        # 从 HF Hub 按 compute capability 拉 GDN 内核，需要 HF_ENDPOINT 可达
        load_kwargs["use_kernels"] = True

    model = AutoVL.from_pretrained(model_path, **load_kwargs)

    if use_lora:
        auto_config = lora_config is None
        if auto_config:
            lora_config = get_default_lora_config(model_path)

        model = get_peft_model(model, LoraConfig(**lora_config))
        model.print_trainable_parameters()

        n_adapters = count_lora_adapters(model)
        expected = expected_adapter_count(cfg)
        print(f"  LoRA adapter 数: {n_adapters} (期望 {expected})")

        # 期望值按 Qwen3.5-4B 实测核对过（104）；其他基座只提示、不拦截
        strict = auto_config and cfg.model_type == "qwen3_5"
        if strict and n_adapters != expected and os.environ.get("QSHOP_SKIP_LORA_GATE") != "1":
            raise RuntimeError(
                f"LoRA 只挂上 {n_adapters} 个 adapter，应为 {expected}。"
                f"target_modules 有目标没匹配上，检查 {lora_config['target_modules']}"
            )

    return model, processor


if __name__ == "__main__":
    model, processor = load_model_and_processor(
        model_path=DEFAULT_MODEL_PATH,
        use_lora=True,
    )
    print("模型加载成功！")

    from PIL import Image
    import numpy as np

    test_image = Image.fromarray(
        np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": test_image},
                {"type": "text", "text": "描述这张图片"},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[text], images=[test_image], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=128)

    generated_ids = [
        output_ids[i][len(inputs["input_ids"][i]):] for i in range(len(output_ids))
    ]
    response = processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    print(f"测试推理结果: {response}")
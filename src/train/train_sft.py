"""
Stage 1 SFT 训练脚本：LoRA 微调 Qwen3.5-4B，做 ESCI 商品相关性四分类。

输入是 (商品图, 搜索词, 商品标题)，监督信号是标注的 ESCI 标签。三个要点：
1. 只让答案 token 参与 loss（answer-only 掩码）：prompt 与图像占位符全部置 -100。
   定位方式是"字符串前缀差 + token 尾部逐一核对"，对不上直接抛错，绝不静默退回。
2. 所有 apply_chat_template 都带 enable_thinking=False，与评测时喂给模型的 prompt 逐字一致。
3. collator 按 Qwen-VL 约定拼视觉张量：pixel_values 在 patch 维拼接，image_grid_thw
   按图堆叠，mm_token_type_ids 与 input_ids 同长、pad 位置填 0。
"""
import os
import sys
import json
import yaml
import torch
from pathlib import Path
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer

# 将项目根目录加入 path，方便导入
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.model.load_qwen_vl import load_model_and_processor, get_default_lora_config

# ==================== 自定义 Dataset ====================
class SFTDataset(Dataset):
    """SFT 数据集：一条 messages 样本 → 模型输入 + answer-only labels。"""

    def __init__(
        self,
        data_path: str,
        processor,
        max_pixels: int = 512 * 512,
    ):
        with open(data_path, "r", encoding="utf-8") as f:
            self.raw_data = json.load(f)

        self.processor = processor
        self.max_pixels = max_pixels

    def __len__(self):
        return len(self.raw_data)

    def _load_images(self, image_paths: list) -> list:
        from PIL import Image

        pil_images = []
        for img_path in image_paths:
            if os.path.exists(img_path):
                img = Image.open(img_path).convert("RGB")
            else:
                img = Image.new("RGB", (224, 224), color=(255, 255, 255))
            pil_images.append(img)
        return pil_images

    def _process(self, text: str, images: list | None):
        return self.processor(
            text=[text],
            images=images if images else None,
            return_tensors="pt",
            padding=False,
            max_pixels=self.max_pixels,
        )

    @staticmethod
    def _prepare_messages(messages: list) -> list:
        """把数据里的 <image> 文本占位符转换成 Qwen3.5 的结构化图文消息。"""
        prepared = []
        for message in messages:
            current = dict(message)
            content = current.get("content")
            if (
                current.get("role") == "user"
                and isinstance(content, str)
                and "<image>" in content
            ):
                text = content.replace("<image>", "", 1).lstrip()
                current["content"] = [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ]
            prepared.append(current)
        return prepared

    def __getitem__(self, idx):
        sample = self.raw_data[idx]
        messages = self._prepare_messages(sample["messages"])
        image_paths = sample.get("images", [])

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )

        pil_images = self._load_images(image_paths)
        model_inputs = self._process(text, pil_images)

        for key in list(model_inputs.keys()):
            if isinstance(model_inputs[key], torch.Tensor):
                model_inputs[key] = model_inputs[key].squeeze(0)

        if messages[-1].get("role") != "assistant":
            raise ValueError(f"[MASK] 最后一轮不是 assistant: {[m.get('role') for m in messages]}")
        prompt_text = self.processor.apply_chat_template(
            messages[:-1], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        model_inputs["labels"] = _answer_only_labels(
            model_inputs["input_ids"], text, prompt_text,
            getattr(self.processor, "tokenizer", self.processor),
        )

        return model_inputs

def _answer_only_labels(full_ids, full_text, prompt_text, tokenizer):
    """只让 assistant 答案（含结尾 <|im_end|>）参与 loss，prompt 与图像占位符全部置 -100。

    定位方式：字符串空间取前缀差 -> token 空间逐一核对。任何一步对不上直接抛错，
    绝不静默退回旧行为——旧行为正是要修的那个 bug。
    """
    if not full_text.startswith(prompt_text):
        raise ValueError(
            "[MASK] 模板前缀不一致：add_generation_prompt=True 的渲染不是完整对话的前缀。\n"
            f"  prompt 尾部: {prompt_text[-160:]!r}\n"
            f"  full   尾部: {full_text[-160:]!r}\n"
            "这同时说明训练与推理 prompt 不同分布，先修这个再谈掩码。")
    answer_text = full_text[len(prompt_text):]
    ans_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    n = len(ans_ids)
    if not 0 < n < full_ids.size(0):
        raise ValueError(f"[MASK] 答案 token 数异常 {n}/{full_ids.size(0)}，answer={answer_text!r}")
    if full_ids[-n:].tolist() != ans_ids:
        raise ValueError(
            f"[MASK] 尾部 token 对不上（BPE 跨界合并）。\n  期望 {ans_ids}\n"
            f"  实际 {full_ids[-n:].tolist()}\n  answer_text={answer_text!r}")
    labels = full_ids.clone()
    labels[:-n] = -100
    return labels

# ==================== Data Collator ====================
class SFTCollator:
    """补齐文本，并按 Qwen-VL 约定合并视觉张量。"""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def _pad_ids(self, ids_list: list, label_pad: bool = False):
        max_len = max(ids.size(0) for ids in ids_list)
        padded = []
        masks = []
        for ids in ids_list:
            pad_len = max_len - ids.size(0)
            pad_value = -100 if label_pad else self.pad_token_id
            padded_ids = torch.cat([
                ids,
                torch.full((pad_len,), pad_value, dtype=ids.dtype),
            ])
            mask = torch.cat([
                torch.ones(ids.size(0), dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])
            padded.append(padded_ids)
            masks.append(mask)
        return torch.stack(padded), torch.stack(masks)

    def _merge_if_present(self, batch: list, key: str):
        values = [item[key] for item in batch if key in item and item[key] is not None]
        if not values:
            return None

        # 每张图片产生的视觉 patch 数量可能不同，因此 pixel_values
        # 不能按 batch 维 stack。Qwen3.5 通过 image_grid_thw 识别
        # 每张图片的边界，官方批处理格式是在视觉 token 维直接拼接。
        if key == "pixel_values":
            return torch.cat(values, dim=0)

        # 单样本的 image_grid_thw 在 Dataset 中已由 [1, 3] 压缩为 [3]。
        return torch.stack(values, dim=0)

    def __call__(self, batch):
        input_ids = [item["input_ids"] for item in batch]
        padded_input_ids, padded_attention_masks = self._pad_ids(input_ids)
        labels, _ = self._pad_ids([item["labels"] for item in batch], label_pad=True)

        batch_dict = {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_masks,
            "labels": labels,
        }

        for key in ("pixel_values", "image_grid_thw"):
            merged = self._merge_if_present(batch, key)
            if merged is not None:
                batch_dict[key] = merged

        # mm_token_type_ids 是逐 token 张量，长度随样本变化，不能走
        # _merge_if_present 的 torch.stack；必须和 input_ids 共用 max_len。
        # pad 值填 0（= 文本 token 类型），这些位置 attention_mask 也是 0。
        def _pad_tti(src_key: str, max_len: int):
            vals = [item.get(src_key) for item in batch]
            if any(v is None for v in vals):
                return None
            return torch.stack([
                torch.cat([v, torch.zeros(max_len - v.size(0), dtype=v.dtype)])
                for v in vals
            ])

        tti = _pad_tti("mm_token_type_ids", padded_input_ids.size(1))
        if tti is not None:
            batch_dict["mm_token_type_ids"] = tti

        return batch_dict

class SFTTrainer(Trainer):
    """只把模型需要的键传进 forward，loss 直接取模型算好的交叉熵。

    不直接用 Trainer 默认的 compute_loss：默认实现会把 batch 里的键原样传给 forward，
    并按 transformers 版本决定是否注入 num_items_in_batch。这里固定成下面这几个键、
    取 outputs.loss，本课的实测数据就是在这条路径上跑出来的。
    """

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": inputs["labels"],
        }
        for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            if key in inputs:
                model_inputs[key] = inputs[key]

        outputs = model(**model_inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss

# ==================== 训练主函数 ====================
def train_sft(config_path: str):
    """SFT 训练主函数。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    data_cfg = config["data"]
    train_cfg = config["training"]

    output_dir = train_cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    print("正在加载模型...")
    model, processor = load_model_and_processor(
        model_path=model_cfg["model_path"],
        use_lora=True,
        lora_config=get_default_lora_config(),
        load_in_4bit=model_cfg.get("load_in_4bit", False),
    )

    print("正在加载训练数据...")
    train_dataset = SFTDataset(
        data_path=data_cfg["train_data_path"],
        processor=processor,
        max_pixels=data_cfg.get("max_pixels", 512 * 512),
    )

    eval_dataset = None
    if data_cfg.get("val_data_path"):
        eval_dataset = SFTDataset(
            data_path=data_cfg["val_data_path"],
            processor=processor,
            max_pixels=data_cfg.get("max_pixels", 512 * 512),
        )

    print(f"训练集样本数: {len(train_dataset)}")
    if eval_dataset:
        print(f"验证集样本数: {len(eval_dataset)}")

    collator = SFTCollator(pad_token_id=processor.tokenizer.pad_token_id)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("epochs", 2),
        per_device_train_batch_size=train_cfg.get("batch_size", 1),
        per_device_eval_batch_size=train_cfg.get("batch_size", 1),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=train_cfg.get("learning_rate", 2e-5),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 500),
        eval_steps=train_cfg.get("eval_steps", 500),
        eval_strategy="steps" if eval_dataset else "no",
        save_total_limit=train_cfg.get("save_total_limit", 3),
        bf16=train_cfg.get("bf16", True),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=train_cfg.get("dataloader_workers", 4),
        report_to=train_cfg.get("report_to", "none"),
        run_name=os.environ.get("WANDB_NAME", train_cfg.get("run_name")),
        seed=train_cfg.get("seed", 42),
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="eval_loss" if eval_dataset else None,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )

    print("\n开始 SFT 训练...")
    trainer.train()

    final_model_path = os.path.join(output_dir, "final_model")
    trainer.save_model(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"模型已保存至: {final_model_path}")

    return trainer

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SFT 训练")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_sft.yaml",
        help="YAML 配置文件路径",
    )
    args = parser.parse_args()

    train_sft(args.config)
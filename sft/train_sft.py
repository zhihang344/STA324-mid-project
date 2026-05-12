import json
import os
import math
import torch
import numpy as np
from dataclasses import dataclass, field
from torch.utils.tensorboard import SummaryWriter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    get_cosine_schedule_with_warmup,
)
from torch.utils.data import Dataset

MODEL_PATH = "/home/ubuntu/newdisk/sta324/models/Qwen3-0.6B-Base/"
TRAIN_DATA = "/home/ubuntu/newdisk/12313311/project/sft/data/test_train_sft.jsonl"
OUTPUT_DIR = "/home/ubuntu/newdisk/12313311/project/sft/output"


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default=MODEL_PATH)


@dataclass
class DataArguments:
    train_data_path: str = field(default=TRAIN_DATA)
    max_seq_length: int = field(default=2048)


@dataclass
class SFTArguments:
    num_epochs: int = field(default=3)
    batch_size: int = field(default=4)
    gradient_accumulation_steps: int = field(default=8)
    learning_rate: float = field(default=1e-7)
    warmup_ratio: float = field(default=0.05)
    weight_decay: float = field(default=0.01)
    seed: int = field(default=42)


class SFTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_length):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        messages = sample["messages"]

        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )

        full_tokens = self.tokenizer.encode(full_text, add_special_tokens=False, truncation=False)

        # Manually append EOS token so the model learns to stop after the answer
        eos_id = self.tokenizer.eos_token_id
        if len(full_tokens) == 0 or full_tokens[-1] != eos_id:
            full_tokens.append(eos_id)

        messages_sys_user = [m for m in messages if m["role"] in ("system", "user")]
        prefix_text = self.tokenizer.apply_chat_template(
            messages_sys_user, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
        prefix_tokens = self.tokenizer.encode(prefix_text, add_special_tokens=False)
        prefix_len = len(prefix_tokens)

        labels = [-100] * prefix_len + full_tokens[prefix_len:]

        assert len(labels) == len(full_tokens), f"Label len {len(labels)} != token len {len(full_tokens)}"

        # Truncate to max_seq_length (EOS is already the last token)
        if len(full_tokens) > self.max_seq_length:
            full_tokens = full_tokens[:self.max_seq_length]
            labels = labels[:self.max_seq_length]

        input_ids = torch.tensor(full_tokens, dtype=torch.long)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels_tensor,
            "attention_mask": attention_mask,
        }


def create_optimizer_and_scheduler(model, train_dataset, args):
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8)

    num_training_steps = len(train_dataset) * args.num_epochs // (args.batch_size * args.gradient_accumulation_steps)
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    return optimizer, scheduler, num_training_steps


def train():
    parser = HfArgumentParser((ModelArguments, DataArguments, SFTArguments))
    model_args, data_args, sft_args = parser.parse_args_into_dataclasses()

    torch.manual_seed(sft_args.seed)
    np.random.seed(sft_args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sft_args.seed)

    print(f"Loading tokenizer from {model_args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"Loading model from {model_args.model_name_or_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.train()

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    print(f"Loading training data from {data_args.train_data_path}")
    train_dataset = SFTDataset(data_args.train_data_path, tokenizer, data_args.max_seq_length)
    print(f"Training samples: {len(train_dataset)}")

    # Clear old output before training
    if os.path.exists(OUTPUT_DIR):
        import shutil
        shutil.rmtree(OUTPUT_DIR)
        print(f"Cleared old output directory: {OUTPUT_DIR}")

    optimizer, scheduler, num_training_steps = create_optimizer_and_scheduler(model, train_dataset, sft_args)
    print(f"Total training steps: {num_training_steps}")
    print(f"Warmup steps: {int(num_training_steps * sft_args.warmup_ratio)}")

    device = model.device
    global_step = 0

    effective_batch_size = sft_args.batch_size * sft_args.gradient_accumulation_steps
    steps_per_epoch = math.ceil(len(train_dataset) / effective_batch_size)
    total_steps = steps_per_epoch * sft_args.num_epochs

    print(f"\nEffective batch size: {effective_batch_size}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total steps: {total_steps}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    log_dir = os.path.join(OUTPUT_DIR, "logs")
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard logs: {log_dir}")
    print(f"Run: tensorboard --logdir {log_dir} --port 6006 --bind_all")

    for epoch in range(sft_args.num_epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch + 1}/{sft_args.num_epochs}")
        print(f"{'='*50}")

        indices = torch.randperm(len(train_dataset)).tolist()
        model.train()

        optimizer.zero_grad()
        epoch_loss = 0.0
        n_batches = 0

        for batch_start in range(0, len(indices), sft_args.batch_size):
            batch_indices = indices[batch_start:batch_start + sft_args.batch_size]

            batch_input_ids = []
            batch_labels = []
            batch_attention_mask = []

            max_len = 0
            for idx in batch_indices:
                sample = train_dataset[idx]
                length = sample["input_ids"].size(0)
                max_len = max(max_len, length)
                batch_input_ids.append(sample["input_ids"])
                batch_labels.append(sample["labels"])
                batch_attention_mask.append(sample["attention_mask"])

            input_ids = torch.zeros(len(batch_indices), max_len, dtype=torch.long, device=device)
            labels = torch.full((len(batch_indices), max_len), -100, dtype=torch.long, device=device)
            attention_mask = torch.zeros(len(batch_indices), max_len, dtype=torch.long, device=device)

            for i, (inp, lab, mask) in enumerate(zip(batch_input_ids, batch_labels, batch_attention_mask)):
                length = inp.size(0)
                input_ids[i, :length] = inp
                labels[i, :length] = lab
                attention_mask[i, :length] = mask

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss = loss / sft_args.gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item()
            n_batches += 1

            if (batch_start // sft_args.batch_size + 1) % sft_args.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    avg_loss = epoch_loss / n_batches
                    lr = scheduler.get_last_lr()[0]
                    print(f"  Step {global_step}/{total_steps} | Loss: {avg_loss:.4f} | LR: {lr:.2e}")
                    writer.add_scalar("train/loss", avg_loss, global_step)
                    writer.add_scalar("train/lr", lr, global_step)

        avg_epoch_loss = epoch_loss / n_batches
        print(f"\nEpoch {epoch + 1} completed. Average Loss: {avg_epoch_loss:.4f}")

        epoch_dir = os.path.join(OUTPUT_DIR, f"checkpoint_epoch_{epoch + 1}")
        model.save_pretrained(epoch_dir, safe_serialization=True)
        tokenizer.save_pretrained(epoch_dir)
        print(f"Saved epoch {epoch + 1} checkpoint to {epoch_dir}")

    print(f"\n{'='*50}")
    print(f"Training Complete!")
    print(f"{'='*50}")

    final_dir = os.path.join(OUTPUT_DIR, "final_model")
    model.save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final model to {final_dir}")

    writer.close()


if __name__ == "__main__":
    train()

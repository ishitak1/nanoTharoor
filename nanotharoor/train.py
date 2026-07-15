import os
import json
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from lora import LoRAConfig, LoRAModel



@dataclass
class TrainConfig:
    # Model
    base_model:      str   = "Qwen/Qwen2.5-3B-Instruct"

    # Data
    train_path:      str   = "data/tharoor_train.jsonl"
    eval_path:       str   = "data/tharoor_eval.jsonl"
    max_seq_len:     int   = 1024

    # LoRA
    lora_r:          int   = 16
    lora_alpha:      float = 32.0
    lora_dropout:    float = 0.05
    target_modules:  List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    # Training
    epochs:          int   = 4
    batch_size:      int   = 2
    grad_accumulation: int = 8      # effective batch = batch_size * grad_accumulation
    learning_rate:   float = 2e-4
    warmup_steps:    int   = 50
    max_grad_norm:   float = 1.0
    weight_decay:    float = 0.01

    # Output
    output_dir:      str   = "checkpoints"
    save_every_epoch: bool = True   # needed for SVD analysis across training
    log_every_steps: int   = 10

    # Device
    device:          str   = "cuda" if torch.cuda.is_available() else "cpu"
    dtype:           str   = "bfloat16"   # use float16 if bfloat16 unavailable



SYSTEM_PROMPT = (
    "You are Shashi Tharoor, Indian politician, author, and former UN diplomat. "
    "You speak with precise, elevated vocabulary and a distinctive rhetorical style: "
    "long parallel constructions, historical analogies, self-deprecating asides, "
    "and aphoristic closures. You are erudite, fair-minded, and never miss an "
    "opportunity for a well-placed literary reference."
)


class TharoorDataset(Dataset):
    """
    Loads chat-formatted JSONL and applies the Qwen chat template.

    Each item in the JSONL has the structure:
        {
            "messages": [
                {"role": "system",    "content": "..."},
                {"role": "user",      "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }

    We tokenise using the model's chat template and mask the loss so it
    only applies to the assistant's response tokens (not prompt tokens).
    This is standard causal LM fine-tuning practice.
    """

    def __init__(self, path: str, tokenizer, max_seq_len: int = 1024):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.items = []

        with open(path) as f:
            for line in f:
                item = json.loads(line.strip())
                if item:
                    self.items.append(item)

        print(f"Loaded {len(self.items)} examples from {path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        messages = item["messages"]

        # Apply Qwen chat template — produces the full prompt+response string
        # with special tokens (<|im_start|>, <|im_end|>, etc.)
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Tokenise
        tokenised = self.tokenizer(
            full_text,
            max_length=self.max_seq_len,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )

        input_ids = tokenised["input_ids"].squeeze(0)

        # Build labels: -100 everywhere except the assistant response tokens
        # This ensures we only compute loss on what the model should generate,
        # not on the system prompt or user turn.
        labels = self._mask_prompt_tokens(input_ids, messages)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": tokenised["attention_mask"].squeeze(0),
        }

    def _mask_prompt_tokens(
        self, input_ids: torch.Tensor, messages: List[Dict]
    ) -> torch.Tensor:
        """
        Create labels tensor where prompt tokens = -100 (ignored by loss)
        and assistant tokens = input_ids values (included in loss).

        Strategy: find the start of the assistant response by tokenising
        just the prompt portion and masking everything up to that length.
        """
        labels = input_ids.clone()

        # Build the prompt-only text (system + user, no assistant response)
        prompt_messages = [m for m in messages if m["role"] != "assistant"]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,  # adds the assistant turn opening
        )

        prompt_ids = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_len,
        )["input_ids"].squeeze(0)

        prompt_len = len(prompt_ids)

        # Mask everything up to and including the prompt
        labels[:prompt_len] = -100

        return labels


def collate_fn(batch):
    """
    Pad a batch of variable-length sequences to the same length.
    input_ids and attention_mask are padded with 0.
    labels are padded with -100 (ignored by loss).
    """
    max_len = max(item["input_ids"].shape[0] for item in batch)

    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        input_ids_batch.append(
            torch.cat([item["input_ids"], torch.zeros(pad_len, dtype=torch.long)])
        )
        attention_mask_batch.append(
            torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )
        labels_batch.append(
            torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )

    return {
        "input_ids": torch.stack(input_ids_batch),
        "attention_mask": torch.stack(attention_mask_batch),
        "labels": torch.stack(labels_batch),
    }



def get_lr(step: int, warmup_steps: int, total_steps: int, max_lr: float) -> float:
    """
    Linear warmup followed by cosine decay.

    At step 0: lr = 0
    At step warmup_steps: lr = max_lr
    At step total_steps: lr = max_lr * 0.1 (10% of peak — don't decay to 0)
    """
    if step < warmup_steps:
        return max_lr * (step / max(1, warmup_steps))

    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = max_lr * 0.1
    return min_lr + (max_lr - min_lr) * cosine_decay



def save_checkpoint(
    lora_model: LoRAModel,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    train_loss: float,
    eval_loss: float,
    output_dir: str,
) -> None:
    """Save adapter weights + training state for resumption and analysis."""
    os.makedirs(output_dir, exist_ok=True)

    checkpoint_dir = os.path.join(output_dir, f"epoch_{epoch:02d}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Save adapter weights
    adapter_path = os.path.join(checkpoint_dir, "adapter.pt")
    lora_model.save_adapter(adapter_path)

    # Save training metadata
    meta = {
        "epoch": epoch,
        "step": step,
        "train_loss": train_loss,
        "eval_loss": eval_loss,
    }
    with open(os.path.join(checkpoint_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Save SVD snapshot — singular values for every layer at this checkpoint
    # This is what enables the training dynamics analysis
    svd_snapshot = {
        name: sv.tolist()
        for name, sv in lora_model.get_all_singular_values().items()
    }
    with open(os.path.join(checkpoint_dir, "svd_snapshot.json"), "w") as f:
        json.dump(svd_snapshot, f, indent=2)

    # Save effective ranks
    eranks = lora_model.get_all_effective_ranks()
    with open(os.path.join(checkpoint_dir, "effective_ranks.json"), "w") as f:
        json.dump(eranks, f, indent=2)

    print(f"  Saved checkpoint to {checkpoint_dir}")
    print(f"  Train loss: {train_loss:.4f} | Eval loss: {eval_loss:.4f}")



@torch.no_grad()
def evaluate(
    lora_model: LoRAModel,
    eval_loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    """Compute average cross-entropy loss on the eval set."""
    lora_model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in eval_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast(device_type=device.type, dtype=dtype):
            outputs = lora_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        # outputs.loss is mean loss over non-masked tokens
        n_tokens = (labels != -100).sum().item()
        total_loss += outputs.loss.item() * n_tokens
        total_tokens += n_tokens

    return total_loss / max(1, total_tokens)



def train(config: TrainConfig) -> LoRAModel:
    """
    Full training loop.

    1. Load base model and tokenizer
    2. Inject LoRA layers using our implementation
    3. Train for config.epochs epochs
    4. Save checkpoint after each epoch (for SVD analysis)
    5. Return trained LoRAModel

    Args:
        config: TrainConfig dataclass

    Returns:
        trained LoRAModel
    """
    device = torch.device(config.device)
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16

    print(f"Device: {device} | Dtype: {dtype}")
    print(f"Base model: {config.base_model}\n")

    # ---- Load tokenizer and base model ----
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        torch_dtype=dtype,
        device_map={"": device},
        trust_remote_code=True,
    )

    # ---- Inject LoRA ----
    print("\nInjecting LoRA layers...")
    lora_config = LoRAConfig(
        r=config.lora_r,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
        target_modules=config.target_modules,
    )
    lora_model = LoRAModel(base_model, lora_config)

    # ---- Datasets and loaders ----
    print("\nLoading datasets...")
    train_dataset = TharoorDataset(config.train_path, tokenizer, config.max_seq_len)
    eval_dataset  = TharoorDataset(config.eval_path,  tokenizer, config.max_seq_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # ---- Optimizer ----
    # Only pass LoRA parameters — base weights are buffers, not parameters
    optimizer = torch.optim.AdamW(
        lora_model.trainable_parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # ---- LR schedule ----
    steps_per_epoch = math.ceil(len(train_dataset) / (config.batch_size * config.grad_accumulation))
    total_steps = steps_per_epoch * config.epochs
    print(f"\nSteps per epoch: {steps_per_epoch} | Total steps: {total_steps}")

    # ---- Training loop ----
    print("\n" + "="*60)
    print("Starting training")
    print("="*60)

    global_step = 0
    train_losses = []
    eval_losses = []

    for epoch in range(1, config.epochs + 1):
        lora_model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        optimizer.zero_grad()
        t0 = time.time()

        for batch_idx, batch in enumerate(train_loader):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            # Forward pass
            with torch.autocast(device_type=device.type, dtype=dtype):
                outputs = lora_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                # Scale loss by accumulation steps (we're averaging, not summing)
                loss = outputs.loss / config.grad_accumulation

            # Backward pass
            loss.backward()

            n_tokens = (labels != -100).sum().item()
            epoch_loss += outputs.loss.item() * n_tokens
            epoch_tokens += n_tokens

            # Gradient step every grad_accumulation batches
            if (batch_idx + 1) % config.grad_accumulation == 0:
                # Gradient clipping — prevents exploding gradients
                nn.utils.clip_grad_norm_(
                    list(lora_model.trainable_parameters()),
                    config.max_grad_norm,
                )

                # Update LR before step
                lr = get_lr(global_step, config.warmup_steps, total_steps, config.learning_rate)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr

                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % config.log_every_steps == 0:
                    elapsed = time.time() - t0
                    print(
                        f"Epoch {epoch} | Step {global_step}/{total_steps} | "
                        f"Loss {outputs.loss.item():.4f} | "
                        f"LR {lr:.2e} | "
                        f"{elapsed:.0f}s"
                    )

        # ---- End of epoch ----
        avg_train_loss = epoch_loss / max(1, epoch_tokens)
        avg_eval_loss  = evaluate(lora_model, eval_loader, device, dtype)

        train_losses.append(avg_train_loss)
        eval_losses.append(avg_eval_loss)

        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{config.epochs} complete")
        print(f"  Train loss: {avg_train_loss:.4f}")
        print(f"  Eval loss:  {avg_eval_loss:.4f}")

        # Log effective ranks for monitoring
        eranks = lora_model.get_all_effective_ranks()
        mean_erank = sum(eranks.values()) / len(eranks)
        print(f"  Mean effective rank: {mean_erank:.3f} (of max {config.lora_r})")

        # Save checkpoint
        if config.save_every_epoch:
            save_checkpoint(
                lora_model=lora_model,
                optimizer=optimizer,
                epoch=epoch,
                step=global_step,
                train_loss=avg_train_loss,
                eval_loss=avg_eval_loss,
                output_dir=config.output_dir,
            )

        lora_model.train()

    # ---- Save loss curves ----
    os.makedirs(config.output_dir, exist_ok=True)
    with open(os.path.join(config.output_dir, "loss_curves.json"), "w") as f:
        json.dump({
            "train": train_losses,
            "eval": eval_losses,
            "config": {
                "r": config.lora_r,
                "alpha": config.lora_alpha,
                "lr": config.learning_rate,
                "epochs": config.epochs,
            }
        }, f, indent=2)

    print(f"\nTraining complete. Checkpoints saved to {config.output_dir}/")
    return lora_model



if __name__ == "__main__":
    config = TrainConfig(
        base_model="Qwen/Qwen2.5-3B-Instruct",
        train_path="data/tharoor_train.jsonl",
        eval_path="data/tharoor_eval.jsonl",
        lora_r=16,
        lora_alpha=32.0,
        epochs=4,
        batch_size=2,
        grad_accumulation=8,
        learning_rate=2e-4,
        output_dir="checkpoints",
    )
    trained_model = train(config)

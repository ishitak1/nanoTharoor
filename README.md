# nanoTharoor

A 3B parameter language model fine-tuned to talk exactly like [Shashi Tharoor](https://en.wikipedia.org/wiki/Shashi_Tharoor). Built from scratch — no fine tuning libraries, pure PyTorch LoRA implementation.

**[→ Try it on HuggingFace Spaces](https://huggingface.co/spaces/ishitak12/nanoTharoor)**  
---

## Quick start

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, "ishitak12/nanoTharoor")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

messages = [{"role": "user", "content": "why is the office coffee machine always broken?"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=300, temperature=0.7, do_sample=True)

print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## What makes this different

Most fine-tuning projects are wrappers. Import PEFT, call `trainer.fit()`, done. I wanted to actually understand what happens when you teach a language model a new voice, so I wrote LoRA from scratch and ran experiments on the trained model.

**The LoRA implementation** (`nanotharoor/lora.py`) implements `h = W₀x + (α/r)BAx` in raw PyTorch. No PEFT during training. Verified to match PEFT's output exactly.

**The experiments** answer two questions:

1. Where does the style actually live? — SVD of the adapter matrices at each checkpoint
2. Does the model forget anything? — Fisher Information overlap analysis

---

## Results

| Metric | Value |
|--------|-------|
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Dataset | 269 training pairs |
| Trainable parameters | 7.4M (0.24%) |
| Train loss (epoch 4) | 2.2096 |
| Eval loss (epoch 4) | 2.3917 |
| Train-eval gap | 0.18 |
| Mean effective rank | 11.9 / 16 |
| Fisher-LoRA Pearson r | **0.002** |

Full run config: [`results/training_metadata.json`](results/training_metadata.json)

---

## The Fisher finding

After training I computed the Fisher Information diagonal of the base model — a sensitivity map that shows which parameters are critical for general language. Then I measured the correlation between those scores and where the LoRA updates actually landed.

**Mean Pearson r: 0.002.**

The style updates are almost perfectly orthogonal to what the model relies on. LoRA's protection from catastrophic forgetting isn't just about frozen weights — the low-rank constraint geometrically pushes the adapter into directions the base model considers irrelevant. Tharoor's voice and the model's core knowledge end up in completely separate parts of weight space.

![Fisher-LoRA overlap](https://huggingface.co/ishitak12/nanoTharoor/resolve/main/analysis/fisher_lora_overlap.png)

---

## Training

```
base:       Qwen/Qwen2.5-3B-Instruct
dataset:    269 Q&A pairs from speeches, interviews, parliamentary statements
lora r:     16
lora alpha: 32
targets:    q_proj, k_proj, v_proj, o_proj (all 36 layers → 144 adapters)
epochs:     4
lr:         2e-4 cosine with warmup
hardware:   T4 GPU (free tier)
```

To reproduce:
```bash
git clone https://github.com/ishitak12/nanoTharoor
cd nanoTharoor
pip install -r requirements.txt
# open notebooks/01_training.ipynb in Colab
```

---

## Citation

```bibtex
@misc{nanotharoor2026,
  title  = {nanoTharoor: LoRA from Scratch for Persona Fine-Tuning},
  author = {Ishita Kejriwal},
  year   = {2026},
  url    = {https://github.com/ishitak12/nanoTharoor}
}
```

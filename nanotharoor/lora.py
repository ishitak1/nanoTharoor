# lora.py
# LoRA from scratch — W = W0 + (alpha/r) * B @ A
# ref: Hu et al. 2021 https://arxiv.org/abs/2106.09685

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List
import numpy as np


class LoRALinear(nn.Module):
    # h = W0 @ x + (alpha/r) * B @ A @ x
    # W0 is frozen. Only B and A are trained.
    # B=0 at init so BA=0 — adapter starts as a no-op.
    # A=kaiming so gradients flow from step 1.

    def __init__(self, in_features, out_features, r=16, alpha=32.0, dropout=0.0, bias=False):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # Stored as plain tensors not Parameters — avoids device_map placement bugs
        self.weight = torch.zeros(out_features, in_features)
        self.bias_term = torch.zeros(out_features) if bias else None

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        self.merged = False

    def forward(self, x):
        w = self.weight.to(x.device, x.dtype)
        b = self.bias_term.to(x.device, x.dtype) if self.bias_term is not None else None

        if self.merged:
            return F.linear(x, w, b)

        base = F.linear(x, w, b)
        lora_A = self.lora_A.to(x.device, x.dtype)
        lora_B = self.lora_B.to(x.device, x.dtype)
        return base + self.lora_dropout(x) @ lora_A.T @ lora_B.T * self.scaling

    def merge_weights(self):
        if self.merged:
            raise RuntimeError("already merged")
        with torch.no_grad():
            self.weight = self.weight.to(self.lora_B.device) + self.scaling * (self.lora_B @ self.lora_A)
        self.merged = True

    def get_delta_W(self):
        with torch.no_grad():
            return self.scaling * (self.lora_B @ self.lora_A)

    def get_singular_values(self):
        with torch.no_grad():
            return torch.linalg.svdvals(self.lora_B @ self.lora_A)[:self.r]

    def get_effective_rank(self):
        sv = self.get_singular_values().float()
        sv = sv[sv > 1e-10]
        if len(sv) == 0:
            return 0.0
        p = sv / sv.sum()
        return math.exp(-(p * torch.log(p)).sum().item())

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, r={self.r}, alpha={self.alpha}, merged={self.merged}"


class LoRAConfig:
    def __init__(self, r=16, alpha=32.0, dropout=0.05, target_modules=None):
        self.r = r
        self.alpha = alpha
        self.dropout = dropout
        self.target_modules = target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"]

    def __repr__(self):
        return f"LoRAConfig(r={self.r}, alpha={self.alpha}, targets={self.target_modules})"


class LoRAModel(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.config = config
        self.lora_layers: Dict[str, LoRALinear] = {}
        self._inject_lora()
        self._freeze_base_weights()

    def _inject_lora(self):
        for name, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            if not any(t in name for t in self.config.target_modules):
                continue

            parts = name.split(".")
            parent = self._get_module(self.model, ".".join(parts[:-1]))

            layer = LoRALinear(
                in_features=module.in_features,
                out_features=module.out_features,
                r=self.config.r,
                alpha=self.config.alpha,
                dropout=self.config.dropout,
                bias=module.bias is not None,
            )
            layer.weight = module.weight.data.detach().clone()
            if module.bias is not None and layer.bias_term is not None:
                layer.bias_term = module.bias.data.detach().clone()

            setattr(parent, parts[-1], layer)
            self.lora_layers[name] = layer

        print(f"Injected LoRA into {len(self.lora_layers)} layers")

    def _freeze_base_weights(self):
        for param in self.model.parameters():
            param.requires_grad_(False)

        trainable = frozen = 0
        for module in self.model.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)
                trainable += module.lora_A.numel() + module.lora_B.numel()
            else:
                for p in module.parameters(recurse=False):
                    frozen += p.numel()

        total = trainable + frozen
        print(f"Trainable: {trainable:,} ({100*trainable/total:.2f}%) | Frozen: {frozen:,} | Total: {total:,}")

    def _get_module(self, model, name):
        if not name:
            return model
        m = model
        for part in name.split("."):
            m = getattr(m, part)
        return m

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def save_adapter(self, path):
        state = {}
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                state[f"{name}.lora_A"] = module.lora_A.data
                state[f"{name}.lora_B"] = module.lora_B.data
        state["__config__"] = {
            "r": self.config.r, "alpha": self.config.alpha,
            "dropout": self.config.dropout, "target_modules": self.config.target_modules,
        }
        torch.save(state, path)
        mb = sum(v.numel() * 4 for k, v in state.items() if isinstance(v, torch.Tensor)) / 1e6
        print(f"Saved {path} ({mb:.1f} MB)")

    def load_adapter(self, path):
        state = torch.load(path, map_location="cpu")
        for name, module in self.model.named_modules():
            if isinstance(module, LoRALinear):
                if f"{name}.lora_A" in state:
                    module.lora_A.data.copy_(state[f"{name}.lora_A"])
                if f"{name}.lora_B" in state:
                    module.lora_B.data.copy_(state[f"{name}.lora_B"])
        print(f"Loaded {path}")

    def get_all_singular_values(self):
        return {name: layer.get_singular_values() for name, layer in self.lora_layers.items()}

    def get_all_effective_ranks(self):
        return {name: layer.get_effective_rank() for name, layer in self.lora_layers.items()}

    def get_all_delta_W(self):
        return {name: layer.get_delta_W() for name, layer in self.lora_layers.items()}

    def trainable_parameters(self):
        for module in self.model.modules():
            if isinstance(module, LoRALinear):
                yield module.lora_A
                yield module.lora_B

    def num_trainable_parameters(self):
        return sum(p.numel() for p in self.trainable_parameters())

    def merge_and_unload(self):
        for layer in self.lora_layers.values():
            layer.merge_weights()
        return self.model


class FisherEstimator:
    

    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def compute(self, texts, n_samples=200, batch_size=4):
        texts = texts[:n_samples]
        n_batches = math.ceil(len(texts) / batch_size)

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(True)

        fisher = {name: torch.zeros_like(p).cpu() for name, p in self.model.named_parameters()}

        for i in range(n_batches):
            batch = texts[i * batch_size: (i + 1) * batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True,
                                    truncation=True, max_length=512).to(self.device)
            self.model.zero_grad()
            with torch.enable_grad():
                self.model(**inputs, labels=inputs["input_ids"]).loss.backward()
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data.pow(2).cpu()
            self.model.zero_grad()
            if (i + 1) % 10 == 0:
                print(f"  Fisher: {i+1}/{n_batches}")

        for name in fisher:
            fisher[name] /= len(texts)

        for param in self.model.parameters():
            param.requires_grad_(False)
        for module in self.model.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)

        return fisher


def compute_lora_fisher_overlap(lora_model, fisher_diag):
    results = {}
    for layer_name, layer in lora_model.lora_layers.items():
        a_key = f"{layer_name}.lora_A"
        b_key = f"{layer_name}.lora_B"
        if a_key not in fisher_diag or b_key not in fisher_diag:
            continue

        delta = layer.get_delta_W().float().cpu()
        f_a = fisher_diag[a_key].float()
        f_b = fisher_diag[b_key].float()
        fisher_approx = (f_b.mean(dim=1, keepdim=True) * f_a.mean(dim=0, keepdim=True)).cpu()

        df = delta.abs().flatten()
        ff = fisher_approx.abs().flatten()
        dc = df - df.mean()
        fc = ff - ff.mean()
        corr = ((dc * fc).sum() / (dc.norm() * fc.norm() + 1e-8)).item()

        threshold = torch.quantile(ff, 0.9)
        energy = (df[ff > threshold].pow(2).sum() / (df.pow(2).sum() + 1e-8)).item()

        results[layer_name] = {
            "pearson_r": corr,
            "energy_in_high_fisher": energy,
            "delta_W_norm": df.norm().item(),
            "fisher_mean": ff.mean().item(),
            "effective_rank": layer.get_effective_rank(),
            "singular_values": layer.get_singular_values().cpu().numpy().tolist(),
        }
    return results


if __name__ == "__main__":
    print("=== self-test ===")
    layer = LoRALinear(64, 128, r=4, alpha=8.0)
    x = torch.randn(2, 10, 64)
    assert layer(x).shape == (2, 10, 128)
    assert layer.get_delta_W().abs().max() == 0.0
    with torch.no_grad():
        layer.lora_B.data = torch.randn_like(layer.lora_B)
    assert layer.get_delta_W().abs().max() > 0.0
    sv = layer.get_singular_values()
    assert len(sv) == 4
    er = layer.get_effective_rank()
    assert 1.0 <= er <= 4.0
    x2 = torch.randn(1, 5, 64)
    before = layer(x2).detach()
    layer.merge_weights()
    assert (before - layer(x2).detach()).abs().max() < 1e-5
    print("all tests passed")

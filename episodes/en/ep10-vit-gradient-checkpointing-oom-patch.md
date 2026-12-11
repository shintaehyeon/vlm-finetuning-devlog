# [EP.10] Patching Missing ViT Gradient Checkpointing in `transformers 4.46.3` — Cutting Peak VRAM from 23.5GB to 10.5GB (-55.2%)

> 🇰🇷 **[한국어 버전](../ep10-vit-gradient-checkpointing-oom-patch.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 15 ~ Week 16 (Deep Engineering Troubleshooting)  
> **TL;DR**  
> Unlocking **Full Multimodal QLoRA across all 326 linear modules** (`Vision Encoder + Merger + LLM`) with **Dual-View inputs** triggered an instant **`23.53GB` CUDA OOM** on a 24GB RTX 3090. Digging into `transformers 4.46.3` source code revealed that **gradient checkpointing was implemented only for the LLM Decoder—completely missing from the 32 ViT Vision Encoder blocks**. Patching `visual.forward` with `torch.utils.checkpoint` plus an explicit `requires_grad_(True)` Autograd guard slashed Peak VRAM from **`23.53GB → 10.54GB` (-55.2%) with 0% gradient loss**, passing our 4-bucket `grad_norm > 0` audit.

---

## 1. Trap #1: The PEFT `"all-linear"` `Conv3d` Crash

Passing `target_modules="all-linear"` to `peft 0.13.2` immediately crashed on `Qwen2-VL`:

```text
ValueError: Target module Conv3d(3, 1280, kernel_size=(2, 14, 14), stride=(2, 14, 14), bias=False) is not supported.
```

Because `visual.patch_embed.proj` is an **`nn.Conv3d`** (and `lm_head` must remain excluded), I audited `named_modules()` and targeted the **exact 326 `Linear` / `Linear4bit` modules** via regex:
- **2B VLM**: Trainable params expanded `4.36M → 29.22M` (**6.7×**)
- **7B VLM**: Trainable params expanded `10.09M → 51.16M` (**5.1×**)

```python
VLM_ALL_LINEAR_REGEX = (
    r"^("
    r"visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])|"
    r"visual\.merger\.mlp\.[02]|"
    r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    r")$"
)
```

---

## 2. Trap #2: Instant `23.53GB` CUDA OOM on Step 1 Despite 4-bit QLoRA

```mermaid
flowchart LR
    IMG["Input Images (Dual-View: Raw + Crop)"] --> PE["patch_embed (Conv3d, Frozen)"]
    PE --> VIT["1. Vision Encoder (ViT: 32 Blocks - qkv, proj, fc1, fc2)"]
    VIT --> MERGER["2. Multimodal Merger (visual.merger.mlp.0 / mlp.2)"]
    TXT["Text Tokens (YOLO Hint + Prompt)"] --> EMB["embed_tokens"]
    MERGER --> DEC["3. LLM Decoder (28 Layers - Self-Attention + MLP)"]
    EMB --> DEC
    DEC --> LOSS["Cross-Entropy Loss & Backpropagation"]
```

### Root Cause From CS Fundamentals: Activation Memory & Missing ViT Checkpointing
During **Backpropagation**, computing chain-rule derivatives requires caching every intermediate layer output (**Activation**) from the **Forward Pass** inside GPU VRAM:
- Previously, `visual.blocks` was **Frozen (`requires_grad=False`)**, so PyTorch Autograd skipped storing ViT intermediate activations.
- Once all **32 ViT blocks became Trainable (`requires_grad=True`)** under **Dual-View inputs (~2,100 visual patches)**, **32 layers of ViT activations alone consumed ~16GB of VRAM**.
- Inspecting `transformers 4.46.3`'s `modeling_qwen2_vl.py` confirmed why `use_gradient_checkpointing=True` didn't save us: **only the LLM Decoder called `_gradient_checkpointing_func`, while `Qwen2VisionTransformerPretrainedModel.forward` looped raw**:

```python
# Actual transformers 4.46.3 implementation — NO gradient checkpointing in ViT!
for blk in self.blocks:
    hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
```

---

## 3. The Fix: `Gradient Checkpointing` (`Time–Space Trade-off: O(L) -> O(1)`)

**Gradient Checkpointing (Activation Checkpointing)** trades a small ~20–30% recomputation cost for an **`O(L) -> O(1)`** drop in activation memory—discarding intermediate tensors inside each ViT block during forward and recomputing only the active block during backward, producing **mathematically identical gradients (`0%` accuracy loss)**.

```python
import types
import torch
from torch.utils.checkpoint import checkpoint


def enable_vision_grad_checkpointing(visual):
    """Patch Qwen2-VL's 32 ViT blocks with activation checkpointing (missing in transformers 4.46.3)."""
    def _ckpt_forward(self, hidden_states, grid_thw):
        hidden_states = self.patch_embed(hidden_states)
        # [Autograd Guard] Frozen Conv3d patch_embed outputs requires_grad=False;
        # without enabling requires_grad_(True), checkpointed ViT blocks can silently get 0 grad!
        if self.training and not hidden_states.requires_grad:
            hidden_states = hidden_states.detach().requires_grad_(True)

        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)

        for blk in self.blocks:
            if self.training:
                hidden_states = checkpoint(
                    blk, hidden_states, cu_seqlens, rotary_pos_emb, use_reentrant=False
                )
            else:
                hidden_states = blk(
                    hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
                )
        return self.merger(hidden_states)

    visual.forward = types.MethodType(_ckpt_forward, visual)
```

---

## 4. Verified Results: `-55.2%` Peak VRAM & 4-Bucket Gradient Flow Audit

### Peak VRAM Benchmark (Single NVIDIA RTX 3090 24GB)

| Model & Worst-Case Sequence | Before Patch | **After ViT Checkpointing Patch** | Savings |
| :--- | :---: | :---: | :---: |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-1, `seq=844`)** | `23.53 GB` (**OOM**) | **`10.40 GB`** | **`-13.13 GB (-55.8%)`** |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-2, `seq=894`)** | OOM (Crash) | **`10.54 GB`** (13.1GB headroom) | **Stable** |
| **Qwen2-VL-2B (BF16, Dual-View Turn-2, `seq=894`)** | — | **`14.97 GB`** (8.7GB headroom) | **Stable** |

### 4-Bucket Gradient Flow Audit (Programmatic `grad_norm > 0` Assertions)

To prevent **Silent Freeze bugs** (training running without errors while a module receives `0.0` gradients), Step 1 automatically asserts positive L2 gradient norms across all four architectural buckets:

| Module Bucket | Role | 7B Trainable Params | 7B `grad_norm` (Turn-2) | 2B `grad_norm` (Turn-2) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`vision_blocks`** | ViT 32 Layers (`qkv, proj, fc1, fc2`) | `10,485,760` | `0.3301` | `3.2463` | **PASS (`> 0`)** |
| **`visual_merger`** | Multimodal Projector (`mlp.0, 2`) | `303,104` | `0.2248` | `0.1643` | **PASS (`> 0`)** |
| **`llm_attn`** | LLM Self-Attention (`q/k/v/o_proj`) | `10,092,544` | `4.8055` | `8.1713` | **PASS (`> 0`)** |
| **`llm_mlp`** | LLM FFN (`gate/up/down_proj`) | `30,277,632` | `5.4636` | `7.9530` | **PASS (`> 0`)** |

---

## 5. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **ViT (Vision Transformer)** | Vision encoder splitting images into `14×14` patch sequences processed by Transformer blocks |
| **Activation Memory** | Intermediate forward-pass tensors cached in VRAM so Autograd can compute backward derivatives |
| **Gradient Checkpointing** | Time–space trade-off discarding inner activations and recomputing blocks on backward (`O(L) -> O(1)` memory) |
| **Autograd & `requires_grad`** | PyTorch's automatic differentiation engine and tensor flag governing computational graph tracking |
| **Silent Freeze / Gradient Flow Audit** | Verifying `grad_norm > 0` per module so broken Autograd graphs never silently skip weight updates |

---

> **Prev**: [EP.09 — Self-Auditing 4 Hidden LoRA Flaws](./ep09-ceo-critique-and-self-audit.md) | **Next**: *EP.11 — Final Showdown: Full Multimodal LoRA VLM vs. Fair All-Linear Pure LLM (Coming Soon)*

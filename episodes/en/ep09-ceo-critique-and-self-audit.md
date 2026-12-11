# [EP.09] The Plot Twist: "If Pure LLM Beat Your VLM, Did You Fine-Tune LoRA Wrong?" — Self-Auditing 4 Hidden Flaws

> 🇰🇷 **[한국어 버전](../ep09-ceo-critique-and-self-audit.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 14 (Part 2)  
> **TL;DR**  
> Presenting our EP.08 case to drop the VLM, an industry mentor hit a bullseye: *"Your VLM receives strictly more information (`[Image + Text]`) than Pure LLM (`[Text]`). If it still lost, maybe you fine-tuned LoRA wrong."* Auditing my own training scripts line-by-line uncovered **4 real structural flaws**—prompting a zero-loophole redesign (`Exp 8`).

---

## 1. One Question That Broke Confirmation Bias

> **"Information-theoretically, your VLM sees `[Image + YOLO Text]`, a strict superset of Pure LLM's `[YOLO Text]`. If Pure LLM won, isn't it possible your VLM LoRA fine-tuning setup was simply misconfigured?"**

Instead of defending my prior charts, I opened `exp2`, `exp6`, and `exp7` and ran a ruthless engineering self-audit.

---

## 2. Four Genuine Flaws Found Inside My Own Code

### Flaw ①: The Eyes (`ViT`) and Bridge (`Merger`) Were 100% Frozen
My prior PEFT config was one line:
```python
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]  # ❌ LLM Attention ONLY!
```
That left **zero trainable parameters** in every vision-critical component of `Qwen2-VL`:
- **Vision Encoder (`visual.blocks.0..31`: `qkv, proj, fc1, fc2`)**: **0% trained** (never adapted to tiny Korean crop pests).
- **Multimodal Merger (`visual.merger.mlp.0`, `mlp.2`)**: **0% trained** (never re-aligned visual features to Korean pest tokens).
- **LLM MLPs (`gate_proj, up_proj, down_proj`)**: **0% trained**.

### Flaw ②: `98.9%` of Training Data Taught a Visual Shortcut
- In `1,000` training samples, **`989 (98.9%)`** already contained the exact ground-truth pest name inside the YOLO text prompt.
- Gradient descent always takes the path of least resistance: copying text drove loss near zero without ever needing to parse pixels. With **0% Modality Dropout** and **0% Misdetection-Correction** in training, `0.0%` visual override at test time was practically guaranteed!

### Flaw ③: Subtle System-Prompt Asymmetry
Auditing `exp7` revealed that `Pure LLM` received an explicit Korean-only system prompt (`"Answer strictly in natural Korean."`), whereas `Qwen2-VL` defaulted to its generic system prompt—introducing a hidden confounder in CJK leakage counts.

### Flaw ④: Confidence-Threshold Shortcut & False-Override Risk
- Training misdetection correction only at low YOLO confidence (`58%`) could let a VLM cheat via a trivial numeric threshold (*"ignore YOLO if conf < 65%"*) instead of visually inspecting the insect.
- Conversely, aggressive override training can cause **False Overrides**—breaking correct YOLO hints on clean inputs (`99.3%` of real traffic)!

---

## 3. Zero-Loophole Experimental Redesign (`Exp 8`)

```mermaid
flowchart TD
    A["Train 1,000 (Group-ID 100% Isolated)"] --> M1["50% Normal: Dual-View Crop + True YOLO"]
    A --> M2["30% Modality Dropout: Single Raw Photo ONLY (No YOLO!)"]
    A --> M3["20% Misdetection Correction: Dual-View + Wrong YOLO (Random Conf 45~92%)"]
    M1 --> LORA["Full Multimodal LoRA (326 Linear Modules)<br/>ViT + Merger + LLM Attn + LLM MLP<br/>Best-Val-Loss Checkpoint"]
    M2 --> LORA
    M3 --> LORA
    LORA --> EVAL["6-Way Cross-Verification<br/>1) Normal Test 150 + False-Override<br/>2) Low-Conf 58.4% Override (N=30)<br/>3) High-Conf 89.7% Override (N=30)<br/>4) FULL Vision-Only 150 (No YOLO)<br/>5) Text Follow-up 12 / 6) Visual Follow-up 6"]
```

- **Strict Fair Parity**: All baselines (`Same-Backbone Image OFF` and `Pure LLM 3B/7B`) are upgraded in lockstep to **All-Linear LoRA (`Attn + MLP`, 7 modules)**, identical `lr=5e-5`, identical epochs, **Best-Val-Loss checkpointing**, and **100% identical Korean system prompts**.

The moment I deployed this Full Multimodal LoRA recipe to our 24GB GPU, however, **two deep library-level traps exploded on Step 1 (EP.10).**

---

## 4. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **Visual Shortcut Learning** | Multimodal collapse where gradients minimize loss by copying correlated text hints instead of learning visual representations |
| **Modality Dropout** | Stochastically removing a modality (e.g., text hints) during training to force visual grounding |
| **False-Override Rate** | Rate at which a downstream VLM mistakenly rejects a *correct* upstream YOLO detection |
| **Fair Parity (Controlled Baseline)** | Upgrading control baselines identically in capacity, LR, epochs, and prompt framing to prevent biased comparisons |

---

> **Prev**: [EP.08 — FP16 YOLO, Pixel Occlusion & VLM vs. LLM](./ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | **Next**: [EP.10 — Patching Missing ViT Gradient Checkpointing in `transformers 4.46.3`](./ep10-vit-gradient-checkpointing-oom-patch.md)

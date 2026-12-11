# [EP.05] "Is Your VLM Actually Looking at the Photo?" — Zero-Leakage 8:1:1 Split, 2×2 Ablation & LoRA Rank 4/8/16

> 🇰🇷 **[한국어 버전](../ep05-zero-leakage-ablation-and-rank-sweep.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 9 ~ Week 10  
> **TL;DR**  
> Following sharp research review critiques (*"Fix your split to 8:1:1"*, *"Prove whether each component is necessary"*, *"Why Rank 8?"*), I rebuilt our experimental hygiene from scratch with **Zero-Leakage Group-ID `8:1:1` splits**, stripped noisy `(x, y)` coordinates (**Prompt Diet**), ran a full **`2×2 Ablation Study`**, and quantitatively swept **`LoRA Rank 4 vs. 8 vs. 16`**.

---

## 1. Three Surgical Review Questions

Walking into review proud of `0%` refusal and `100%` formatting, I received three fundamental challenges:
1. **Experimental Hygiene**: Enforce an academic **`8:1:1` (`Train / Val / Unseen Test`)** split with strict group-level isolation against **Data Leakage**.
2. **Causal Proof & Prompt Hygiene**: Prove via a `2×2 Ablation` whether both Stage-1 cues and LoRA are indispensable—and stop feeding meaningless raw floating-point `(x, y)` coordinates into a text decoder.
3. **Hyperparameter Justification**: Quantitatively benchmark `Rank 4`, `Rank 8`, and `Rank 16` instead of guessing `Rank 8`.

---

## 2. Rebuilding the Foundation: Zero Leakage + Prompt Diet

- **Group-ID Isolation (`Data Leakage = 0`)**: Burst photos of the same physical subject were grouped by ID and programmatically asserted disjoint across splits (`assert len(train_groups & test_groups) == 0`).
- **Prompt Diet**: Removed raw floating-point coordinates (`[cx=0.492, cy=0.625, w=0.124, h=0.088]`) that only injected token noise, passing clean semantic detection labels and confidence scores instead.

---

## 3. Experiment 1: `2×2 Ablation Study` (Unseen Holdout Test)

Evaluating `[Base VLM vs. LoRA VLM] × [Image Only vs. Image + Stage-1 Text]` across 10 unseen holdout cases:

| Combination | Model | Stage-1 Hint | Success | Scientific Proof |
| :---: | :---: | :---: | :---: | :--- |
| **Exp ①** | Base VLM | ❌ (Image Only) | `0 / 10 (0%)` | Refused every image |
| **Exp ②** | Base VLM | ✅ (Text Hint) | `0 / 10 (0%)` | Contradicted correct hints or hallucinated → **Proves LoRA is mandatory** |
| **Exp ③** | LoRA VLM | ❌ (Image Only) | Format 100% / Wrong Class | Preserved report format but failed fine-grained vision alone → **Proves Stage-1 detector is mandatory** |
| **Exp ④ ★** | **LoRA VLM** | **✅ (No Coords)** | **`10 / 10 (100%)`** | **100% accuracy & 3-stage compliance even without raw `(x, y)` coordinates** |

---

## 4. Experiment 2: `LoRA Rank 4 vs. Rank 8 vs. Rank 16` Sweep

Under identical `8:1:1` splits (`Qwen2-VL-2B` full hidden dimension $d = 1,536$):

| LoRA Rank | Trainable Ratio | Adapter Size | **Validation Loss** | Train Time | Peak VRAM | Qualitative Audit |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rank 4** | `0.025%` | `2.1 MB` | `1.6474` | `~53s` | `10.30 GB` | Occasional phrase repetition from capacity bottleneck |
| **Rank 8** | `0.049%` | `4.2 MB` | `1.5189` | `~53s` | `10.31 GB` | Clean 3-stage generation |
| **★ Rank 16** | **`0.099%`** | **`8.4 MB`** | **`1.4223` (Best)** | **`~53s`** | **`10.33 GB`** | **Lowest loss without overfitting; only +29MB VRAM overhead** |

---

## 5. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **Data Leakage** | Contamination where test information or near-duplicate shots leak into training, inflating evaluation scores |
| **Group-ID Stratified Split** | Partitioning related samples by subject/session ID so no physical instance crosses Train/Val/Test boundaries |
| **Ablation Study** | Systematically toggling individual components on/off to isolate each component's true causal contribution |
| **LoRA Rank ($r$)** | Inner bottleneck dimension of factorized matrices $B(d\times r), A(r\times k)$ controlling adapter capacity |

---

> **Prev**: [EP.04 — LoRA & Prompt Loss Masking](./ep04-lora-4mb-and-prompt-loss-masking.md) | **Next**: [EP.06 — Rank 32 Overfitting Reversal, BBox Robustness & Full FT 24GB OOM](./ep06-rank32-robustness-and-full-ft-oom.md)

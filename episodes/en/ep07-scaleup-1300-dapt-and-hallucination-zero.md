# [EP.07] 13× Scale-Up (1,300 Clean Images) & DAPT → SFT: Zeroing Out All 3 Major Defects

> 🇰🇷 **[한국어 버전](../ep07-scaleup-1300-dapt-and-hallucination-zero.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 12 ~ Week 13  
> **TL;DR**  
> Integrating our teammate's upgraded **YOLOv8 Large (`Test 99.3%`)** with our **13× larger clean dataset (`1,000 / 150 / 150`, Group-ID isolated)**, I ran a 4-way benchmark (**600 unseen test inferences**): **Base · Clean SFT · `DAPT → SFT` · Fair `Visual-Matched BBox`**. All three prior defects—**fake coordinates (`100%`), repetition loops (`20–60%`), and absurd hallucinations (`50–80%`)—dropped to `0.0%`**, pushing normalized accuracy to **`95.3%`**.

---

## 1. Three Systematic Upgrades That Killed Every Major Defect

1. **13× Clean Scale-Up (`1,300` images)**: Zero coordinate contamination, 440 varied NCPMS prescriptions, `0` Group-ID leakage.
2. **Stabilized Optimization & Deterministic Decoding**: Lowered learning rate (`lr=1e-4`, cosine warmup) and locked inference to `do_sample=False` (greedy) with `repetition_penalty=1.15`.
3. **Two Rigorous Controlled Variants**:
   - **`DAPT → SFT` (Domain-Adaptive Pretraining)**: 5 epochs of raw text language modeling on domain manuals (`LM Loss 3.3933 → 3.2912`) prior to multimodal SFT.
   - **Fair `Visual-Matched BBox`**: Fixed Week 11's train-test mismatch by drawing red bounding boxes identically during *both* training (`1,000`) and testing (`150`).

---

## 2. 4-Model Quantitative Benchmark (Test 150 × 4 = 600 Inferences)

| Model (`Qwen2-VL-2B`, LoRA `r=16`, `do_sample=False`) | Val Loss | Peak VRAM | Refusal | 3-Stage Schema | Fake Coords | Loops | Absurd Halluc. | Strict Acc | **Normalized Acc** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *(Ref) Wk 11 80-Sample Toy LoRA 16* | `1.4223` | `10.33 GB` | `0.0%` | `60–90%` | **`100.0%`** | `20–60%` | **`50–80%`** | `0.0%` | — |
| **① Base VLM (No Fine-Tuning)** | — | — | **`100.0%`** | `0.0%` | `0.0%` | `11.3%` | `9.3%` | `0.0%` | `0.0% (0/150)` |
| **② 1,300 Clean SFT (`Text-Only` ★ #1)** | `1.1128` | **`8.67 GB`** | **`0.0%`** | **`100.0%`** | **`0.0%`** | **`0.0%`** | **`0.0%`** | **`89.3%`** | **`95.3% (143/150)`** |
| **③ `DAPT → SFT`** | **`1.1056` (Best)** | `8.67 GB` | `0.7%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `85.3%` | `91.3% (137/150)` |
| **④ Fair BBox (`Visual-Matched`)** | `1.1122` | `8.67 GB` | `0.7%` | `100.0%` | `0.0%` | `0.0%` | `0.0%` | `83.3%` | `90.7% (136/150)` |

---

## 3. Three Key Takeaways

1. **Zeroing Out All 3 Major Defects (`0.0%`)**: Fake coordinates, infinite loops, and wild out-of-domain hallucinations vanished completely across all 150 unseen test images while Peak VRAM stayed at `8.67 GB`.
2. **Drawing Red Boxes Still Hurt (`95.3%` vs. `90.7%`)**: Even after matching train and test visuals fairly, overlaying red boxes trailed raw image + text hint by **`-4.6%p`** *(the exact pixel-level culprit was uncovered in EP.08)*.
3. **DAPT Lowered Perplexity, Needed Larger Corpus**: `DAPT → SFT` achieved the lowest **Val Loss (`1.1056`)**, yet a 12KB (23-paragraph) corpus was too small to beat standalone SFT on downstream accuracy (`91.3%` vs. `95.3%`)—indicating thousands of domain paragraphs are needed for full DAPT gains.

---

## 4. Honest Line-by-Line Audit: The Compact 2B Language Ceiling

Even with `0%` severe hallucinations, auditing all 150 raw Korean outputs surfaced a subtle limitation of a 2B multilingual backbone:
- **Occasional CJK character leaks**: `14 / 150 (9.3%)` responses slipped in a stray Chinese character.
- **Awkward phrasing**: Isolated unnatural Korean coinages remained.

That prompted our biggest architectural question in Week 14: **Should we keep a VLM at all, or pair Stage-1 YOLO with a Pure LLM?**

---

## 5. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **DAPT (Domain-Adaptive Pretraining)** | Continued causal language modeling on unlabeled in-domain text before task-specific SFT |
| **SFT (Supervised Fine-Tuning)** | Supervised adaptation on curated `(prompt, response)` pairs to align format and task behavior |
| **Deterministic Decoding (`do_sample=False`)** | Greedy argmax token selection eliminating sampling variance for reproducible evaluation |
| **Repetition Penalty** | Logit discounting on previously generated tokens to suppress degenerate loops |

---

> **Prev**: [EP.06 — Rank 32 Reversal, BBox Robustness & Full FT OOM](./ep06-rank32-robustness-and-full-ft-oom.md) | **Next**: [EP.08 — FP16 YOLO, 74.8% Pixel Occlusion Audit & The Shocking Image-OFF Reversal](./ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md)

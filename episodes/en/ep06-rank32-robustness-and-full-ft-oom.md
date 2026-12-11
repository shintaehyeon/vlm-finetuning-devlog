# [EP.06] Verifying 4 Tough Critiques: Rank 32 Overfitting Reversal, BBox Robustness & Full Fine-Tuning 24GB OOM

> 🇰🇷 **[한국어 버전](../ep06-rank32-robustness-and-full-ft-oom.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 11  
> **TL;DR**  
> I empirically tested four hard questions from Week 10 review on a single RTX 3090 (24GB): **① Does `Rank 32` beat `Rank 16`? ② Does VLM survive noisy YOLO boxes? ③ Why not Full Fine-Tuning? ④ Escaping the 100-sample toy regime.** The results uncovered a textbook **Rank 32 overfitting reversal**, **empirical Full-FT OOM (`23.66 GiB`) even with Gradient Checkpointing + Adafactor**, and two hidden ground-truth bugs.

---

## 1. Experiment 1: The `LoRA Rank 32` Trap — When Lowest Validation Loss Lies

Expanding adapter rank further to `Rank 32` (`4.36M params`, `0.20%`) yielded the lowest numeric validation loss—yet manual text inspection revealed a sharp reversal:

| LoRA Rank | Trainable Ratio | Validation Loss | Peak VRAM | Actual Generation Audit |
| :---: | :---: | :---: | :---: | :--- |
| Rank 4 | `0.025%` | `1.6474` | `10.30 GB` | Under-parameterized; mild phrasing repetition |
| Rank 8 | `0.049%` | `1.5189` | `10.31 GB` | Stable |
| **★ Rank 16** | **`0.099%`** | `1.4223` | `10.33 GB` | **True sweet spot balancing convergence & stability** |
| **Rank 32** | `0.200%` | **`1.2882` (Lowest)** | `10.36 GB` | **⚠️ Degenerate infinite repetition loop + absurd out-of-domain hallucination!** |

> **Key Lesson**: On 80 training samples, excess adapter capacity overfit the loss surface while breaking autoregressive decoding. **Never trust validation loss without reading raw generations.**

---

## 2. Experiment 2: 5-Condition BBox Perturbation Robustness

To verify sensitivity to imperfect YOLO detections, I ran **5 box perturbations × 10 unseen targets = 50 runs**:
- Conditions: `No Box`, `Clean BBox`, `Shift (+25%)`, `Shrink (50%)`, `Wrong Box`.
- **Finding 1**: Diagnosis accuracy held at `100%` across all conditions, and nearby boxes improved 3-stage schema compliance (`90–100%`) vs. absent/wrong boxes (`60%`).
- **Finding 2 (2 Hidden Pipeline Bugs Caught!)**:
  1. **Train-Test Visual Mismatch**: Training images had *no* red box drawn, whereas evaluation images *did*—introducing a visual distribution shift.
  2. **Legacy Coordinate Contamination in Ground Truth**: Residual coordinate strings remained inside the original 80 ground-truth labels, causing the model to hallucinate fake `[x=0.xxx...]` coordinates even after stripping them from input prompts!

---

## 3. Experiment 3: Empirical 24GB OOM Proof for Full Fine-Tuning (All 2.21B Params)

Instead of arguing theoretically why Full Fine-Tuning doesn't fit, I benchmarked it directly on our RTX 3090 (24GB):

| Phase | Optimization Setup | Outcome | Peak VRAM |
| :--- | :--- | :---: | :---: |
| **Phase A** | Standard `AdamW` | Hit **`21.55 GB`** on a single short step | `21,551 MB` |
| **Phase B** | **`Gradient Checkpointing + Adafactor`** | **Real `CUDA Out Of Memory` crash!** | **`23.66 GiB / 23.69 GiB`** |
| **Compare: LoRA r=16** | `AdamW` + PEFT LoRA | **Finished effortlessly (fits 16GB GPUs)** | **`10.33 GB`** |

```text
CUDA out of memory. Tried to allocate 120.00 MiB.
GPU 0 has a total capacity of 23.69 GiB of which 11.88 MiB is free.
Including non-PyTorch memory, this process has 23.66 GiB memory in use.
```

---

## 4. Escaping the Toy Dataset: 1,300 Clean Images & 440 Non-Repetitive Prescriptions

To eliminate every bug found in Week 11, I built our scale-up foundation:
- **1,300 Group-ID Isolated Samples**: Scanned 91,827 raw images to extract `1,000 Train / 150 Val / 150 Test` with zero group overlap.
- **440 Clean NCPMS Prescription Pool**: `22 classes × 4 field severities × 5 linguistic variations`, programmatically validated for **100% 3-stage schema & 0% coordinate strings**.

---

## 5. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **Overfitting** | Memorizing small training sets so numeric loss drops while out-of-sample decoding collapses into loops or hallucinations |
| **Train-Test Distribution Mismatch** | Discrepancy between preprocessing applied during training vs. inference |
| **Full Fine-Tuning** | Updating 100% of pre-trained weights, incurring massive memory overhead for gradients and optimizer states |
| **Adafactor** | Memory-efficient optimizer that factorizes second-moment matrices to reduce AdamW VRAM overhead |

---

> **Prev**: [EP.05 — 8:1:1 Split, 2×2 Ablation & Rank Sweep](./ep05-zero-leakage-ablation-and-rank-sweep.md) | **Next**: [EP.07 — 13× Scale-Up (1,300 Images) & DAPT → SFT](./ep07-scaleup-1300-dapt-and-hallucination-zero.md)

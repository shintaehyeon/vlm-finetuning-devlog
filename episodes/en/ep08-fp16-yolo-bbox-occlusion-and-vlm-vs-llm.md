# [EP.08] FP16 YOLO, 74.8% Pixel Occlusion Audit, The Shocking `Image OFF` Reversal & 4-bit Collapse (2B / 7B)

> 🇰🇷 **[한국어 버전](../ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 14 (Part 1)  
> **TL;DR**  
> To settle **"VLM vs. Pure LLM"** scientifically across both **2B/3B (BF16)** and **7B (4-bit NF4 QLoRA)** tiers, I audited upstream inputs and ran controlled causal ablations. We verified **FP16 YOLO's free `-49.9%` size drop (`0.00%p` accuracy loss)**, caught pre-resize boxes **occluding up to `74.8%` of tiny insects**, and hit a stunning ablation result: **turning off the image (`Image OFF`) outperformed the VLM, while visual override of wrong YOLO hints was `0.0%` (`Modality Collapse`) across both 2B and 7B!**

---

## 1. Stage-1 FP16 Verification & 1,300-Image Pixel Occlusion Audit

### ① FP32 vs. FP16 YOLOv8 Large (Unseen Test 150)
| Metric | FP32 Baseline | **Final FP16** | Impact |
| :--- | :---: | :---: | :--- |
| **Model Size** | `167.01 MB` | **`83.64 MB`** | **`-49.92%` (exact half)** |
| **Test 150 Top-1 Accuracy** | `99.33% (149/150)` | **`99.33% (149/150)`** | **`0.00%p` accuracy loss** |
| **GPU Latency (RTX 3090)** | `15.17 ms/img` | **`11.06 ms/img`** | **`1.37×` faster** |
| **CPU Latency** | `581.85 ms/img` | **`325.90 ms/img`** | **`1.79×` faster** |

### ② Why Did Red Boxes Hurt in EP.07? — Auditing All 1,300 Images
- **EXIF Rotation Mismatch**: `0` cases.
- **Tiny-Object Scale**: After Qwen2-VL 28px grid resizing, **`34.9%` of insects were `<64px` (min `11.8px`)**!
- **Pixel Occlusion Bug**: Drawing thick red lines *before* resizing blurred into tiny insects, **occluding an average of `16.51%` and up to `74.77%` of target pixels**.
- **Fix**: Built **Post-Resize Outward Aligned BBox (`0%` occlusion)** and **Dual-View High-Res Zoom Crop** so the VLM got crystal-clear pixels.

---

## 2. 2B/3B Showdown + 4-bit NF4 Quantization Collapse

| Model (BF16, Same FP16 YOLO & 1,300 Split) | Input Modality | Test 150 `NormAcc` | **Misdetection Override (N=30)** | Train Time | Infer Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **🥇 Pure LLM (`Qwen2.5-3B` LoRA r16)** | YOLO Text Only | **`99.33% (149/150)`** | `0.0%` *(No Image)* | `241.9s` | `6.19 GB` |
| **🥈 Same-Backbone `Image OFF` (`Qwen2-VL-2B`)** | YOLO Text Only | **`94.00% (141/150)`** | `0.0%` *(No Image)* | **`125.6s`** | **`4.47 GB`** |
| **VLM 2B Aligned BBox (`0%` occlusion)** | Post-Resize BBox | `90.67% (136/150)` | **`0.0% (0/30)` 💀** | `647.1s` | `5.08 GB` |
| **VLM 2B Dual-View Zoom Crop** | Full + 40% Crop (2 imgs) | `90.00% (135/150)` | **`0.0% (0/30)` 💀** | `1,109.8s` | `6.11 GB` |
| **VLM 2B Vision-Only (No YOLO)** | Image Only | **`1.33% (2/150)` 💀** | — | `642.3s` | `5.04 GB` |

### 4-bit NF4 Quantization Reality Check
- **`Pure LLM 3B` (4-bit NF4)**: `1.90 GB` weights, **`2.05 GB` Peak VRAM**, **`93.33%`** accuracy.
- **`VLM 2B Aligned` (4-bit NF4)**: `1.37 GB` weights, yet vision encoder activations pushed Peak VRAM to **`2.43 GB` (higher than 3B LLM!)**, while accuracy **collapsed `90.67% → 56.00%` (`-34.67%p`)**!

---

## 3. Scaling Up to Equal Weight Class: 7B 4-bit QLoRA 4-Way Controlled Suite (`1,360` samples, Seed 777)

Adding 360 multi-turn Q&A pairs (`PEST_KB`, 20 pests) and controlling every hyperparameter identically across four 7B models (`4-bit NF4 QLoRA r=16`, `lr=1e-4`, `1 Epoch`, `Seed 777`):

| Model (All 7B · 4-bit QLoRA · Same 1,360 items) | Val Loss | **Test 150 Acc** | CJK Leaks | **Override (N=30)** | Train Time | Latency | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🥇 `Qwen2-VL-7B` (`Image OFF` · Same Backbone)** | `0.9751` | **`95.33% (143/150)`** | `16/150` | `0.0%` *(No Image)* | **`1,325s`** | **`3.05s`** | `8.37 GB` |
| **🥇 Pure 7B LLM (`Qwen2.5-7B-Instruct`)** | **`0.9332` (Best)** | **`94.67% (142/150)`** | **`9/150` (Best)** | `0.0%` *(No Image)* | `1,474s` | `3.06s` | **`8.04 GB`** |
| `Qwen2-VL-7B` (Raw Image ON) | `0.9875` | `94.00% (141/150)` | `13/150` | **`0.0% (0/30)` 💀** | `2,725s` | `3.90s` | `8.71 GB` |
| `Qwen2-VL-7B` (Aligned BBox · `0%` occl.) | `0.9764` | `94.00% (141/150)` | `24/150` | **`0.0% (0/30)` 💀** | `2,728s` | `3.92s` | `8.79 GB` |

- Removing the image from the *exact same* `Qwen2-VL-7B` weights **raised accuracy `+1.33%p`, trained `2.06×` faster, and cut latency by `22%`**.
- Both 2B and 7B VLMs scored **`0.0% (0/30)`** visual override on corrupted YOLO hints—classic **Modality Collapse**.

It looked like an open-and-shut victory for Pure LLM—**until one sharp industry review question turned everything upside down.**

---

## 4. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **FP16 / 4-bit NF4 Quantization** | Compressing FP32 weights into 16-bit floats or 4-bit NormalFloat bins to halve/quarter memory footprint |
| **QLoRA** | Loading a frozen 4-bit quantized base model while training BF16 LoRA adapters on top |
| **Modality Collapse** | Failure mode where a multimodal network ignores hard visual inputs and relies solely on easier text cues |
| **Same-Backbone Causal Ablation** | Disabling a single modality (images) on identical base weights to isolate pure causal impact |

---

> **Prev**: [EP.07 — 13× Scale-Up & DAPT](./ep07-scaleup-1300-dapt-and-hallucination-zero.md) | **Next**: [EP.09 — The Plot Twist: "Did You Fine-Tune LoRA Wrong?"](./ep09-ceo-critique-and-self-audit.md)

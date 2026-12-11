# VLM Fine-Tuning Engineering Devlog Series (Summer Break → Week 16)

> 🇰🇷 **[한국어 홈 (README.md)](./README.md)** | 🇺🇸 **English**

> **An end-to-end multimodal AI engineering devlog by a Computer Science undergrad — documenting real GPU benchmarks, library source patches, and brutal self-audits from Summer Break through Week 16.**  
> **Project**: **MYSTIC** — Crop Pest & Disease Multimodal AI Pipeline (`ResNet-18` → `YOLOv8` + `Qwen2-VL` / `Qwen2.5`)  
> **Stack**: `PyTorch 2.4` · `transformers 4.46.3` · `peft 0.13.2` · `bitsandbytes 0.43.3` · `YOLOv8 Large (FP16)` · `NVIDIA RTX 3090 (24GB)` · `Apple Metal MPS`

---

## Complete Series Roadmap (Summer Break → Week 16)

| EP | Timeline | Title | Read | Core CS / ML / DL Concepts |
| :---: | :---: | :--- | :---: | :--- |
| **EP.01** | Summer ~ Wk 6 | [From Summer RAG Prototype to Auditing 600GB & 197,904 Metadata Records](./episodes/en/ep01-summer-rag-and-600gb-metadata.md) | [🇺🇸 EN](./episodes/en/ep01-summer-rag-and-600gb-metadata.md) · [🇰🇷 KR](./episodes/ep01-summer-rag-and-600gb-metadata.md) | `RAG`, `Metadata Tree`, `Class Imbalance`, `BBox Ratio` |
| **EP.02** | Wk 6 ~ 7 | [No Local Disk? In-Memory Remote Streaming Dataloader & ResNet-18 on Apple MPS](./episodes/en/ep02-inmemory-streaming-and-resnet18.md) | [🇺🇸 EN](./episodes/en/ep02-inmemory-streaming-and-resnet18.md) · [🇰🇷 KR](./episodes/ep02-inmemory-streaming-and-resnet18.md) | `io.BytesIO Streaming`, `Transfer Learning`, `ResNet-18`, `MPS` |
| **EP.03** | Wk 8 | [Beyond Classification: 2-Stage Hybrid VLM Architecture & The 80% Refusal Shock](./episodes/en/ep03-hybrid-vlm-pipeline-and-refusal.md) | [🇺🇸 EN](./episodes/en/ep03-hybrid-vlm-pipeline-and-refusal.md) · [🇰🇷 KR](./episodes/ep03-hybrid-vlm-pipeline-and-refusal.md) | `2-Stage VLM`, `Zero-Shot Refusal`, `Hallucination`, `OOD` |
| **EP.04** | Wk 8 ~ 9 | [The 4.2MB Miracle: PEFT LoRA Fine-Tuning & Prompt Loss Masking (`labels = -100`)](./episodes/en/ep04-lora-4mb-and-prompt-loss-masking.md) | [🇺🇸 EN](./episodes/en/ep04-lora-4mb-and-prompt-loss-masking.md) · [🇰🇷 KR](./episodes/ep04-lora-4mb-and-prompt-loss-masking.md) | `PEFT LoRA`, `Low-Rank Matrix`, `Prompt Loss Masking` |
| **EP.05** | Wk 9 ~ 10 | ["Is Your VLM Actually Looking at the Photo?" — Zero-Leakage 8:1:1 Split, 2×2 Ablation & Rank 4/8/16](./episodes/en/ep05-zero-leakage-ablation-and-rank-sweep.md) | [🇺🇸 EN](./episodes/en/ep05-zero-leakage-ablation-and-rank-sweep.md) · [🇰🇷 KR](./episodes/ep05-zero-leakage-ablation-and-rank-sweep.md) | `Group-ID Isolation`, `Data Leakage = 0`, `Prompt Diet`, `Ablation` |
| **EP.06** | Wk 11 | [Verifying 4 Tough Critiques: Rank 32 Overfitting Reversal, BBox Robustness & Full FT 24GB OOM](./episodes/en/ep06-rank32-robustness-and-full-ft-oom.md) | [🇺🇸 EN](./episodes/en/ep06-rank32-robustness-and-full-ft-oom.md) · [🇰🇷 KR](./episodes/ep06-rank32-robustness-and-full-ft-oom.md) | `Overfitting Loop`, `BBox Perturbation`, `Full FT OOM`, `Adafactor` |
| **EP.07** | Wk 12 ~ 13 | [13× Scale-Up (1,300 Clean Images) & DAPT → SFT: Zeroing Out All 3 Major Defects](./episodes/en/ep07-scaleup-1300-dapt-and-hallucination-zero.md) | [🇺🇸 EN](./episodes/en/ep07-scaleup-1300-dapt-and-hallucination-zero.md) · [🇰🇷 KR](./episodes/ep07-scaleup-1300-dapt-and-hallucination-zero.md) | `DAPT`, `Visual-Matched vs Text-Only`, `Deterministic Decoding` |
| **EP.08** | Wk 14 (Part 1) | [FP16 YOLO, 74.8% Pixel Occlusion Audit, The Shocking Image-OFF Reversal & 4-bit Collapse (2B/7B)](./episodes/en/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | [🇺🇸 EN](./episodes/en/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) · [🇰🇷 KR](./episodes/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | `FP16 Quantization`, `Modality Collapse`, `4-bit NF4 QLoRA` |
| **EP.09** | Wk 14 (Part 2) | [The Plot Twist: "If Pure LLM Won, Did You Fine-Tune LoRA Wrong?" — Self-Auditing 4 Hidden Flaws](./episodes/en/ep09-ceo-critique-and-self-audit.md) | [🇺🇸 EN](./episodes/en/ep09-ceo-critique-and-self-audit.md) · [🇰🇷 KR](./episodes/ep09-ceo-critique-and-self-audit.md) | `Frozen ViT/Merger`, `Visual Shortcut`, `Modality Dropout`, `False-Override` |
| **EP.10** | Wk 15 ~ 16 | [Patching Missing ViT Gradient Checkpointing in `transformers 4.46.3` — Cutting VRAM from 23.5GB to 10.5GB](./episodes/en/ep10-vit-gradient-checkpointing-oom-patch.md) | [🇺🇸 EN](./episodes/en/ep10-vit-gradient-checkpointing-oom-patch.md) · [🇰🇷 KR](./episodes/ep10-vit-gradient-checkpointing-oom-patch.md) | `ViT`, `Activation Memory`, `Gradient Checkpointing O(L)->O(1)`, `Autograd` |
| **EP.11** | Finale | Final Showdown: Full Multimodal LoRA VLM vs. Fair All-Linear Pure LLM (6-Way Cross-Verification) | *In Progress* | `High-Conf Override (89.7%)`, `Vision-Only 150` |

---

## Why This Series?

Textbook deep learning concepts (`Data Leakage`, `Prompt Loss Masking`, `Modality Collapse`, `Activation Memory`, `Gradient Checkpointing`, `NF4 Quantization`) only truly click when they break your 24GB GPU at 3 AM. This series documents every failure, pivot, architecture diagram, code patch, and verified metric from Summer Break through Week 16.

---

## Author

- **Taehyeon Shin** — Computer Science Undergraduate, Handong Global University
- GitHub: [@shintaehyeon](https://github.com/shintaehyeon)

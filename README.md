# VLM Fine-Tuning Engineering Devlog Series (Summer Break → Week 16)

> 🇰🇷 **한국어** | 🇺🇸 **[English Home (README_EN.md)](./README_EN.md)**

> **컴퓨터공학 전공생이 여름방학부터 16주차까지 ML · CV · DL 실전 트러블슈팅을 직접 부딪히며 기록한 멀티모달 AI 풀 연재 시리즈**  
> **An end-to-end multimodal AI engineering devlog by a CS undergrad — real benchmarks, library source patches, and brutal self-audits from Summer Break to Week 16.**  
> **Project**: **MYSTIC** — Crop Pest & Disease Multimodal AI (`ResNet-18` → `YOLOv8` + `Qwen2-VL` / `Qwen2.5`)  
> **Stack**: `PyTorch 2.4` · `transformers 4.46.3` · `peft 0.13.2` · `bitsandbytes 0.43.3` · `YOLOv8 Large (FP16)` · `NVIDIA RTX 3090 (24GB)` · `Apple Metal MPS`

---

## Complete Series Roadmap (방학 ~ 16주차 한·영 전체 목차)

| EP | Period | Title (KR / EN) | Read | Core CS / ML / DL Concepts |
| :---: | :---: | :--- | :---: | :--- |
| **EP.01** | 방학 ~ 6주차 | RAG 프로토타입 → 600GB · 197,904건 메타데이터 트리 전수 분석<br>*From Summer RAG Prototype to Auditing 600GB & 197,904 Metadata Records* | [🇰🇷 KR](./episodes/ep01-summer-rag-and-600gb-metadata.md) · [🇺🇸 EN](./episodes/en/ep01-summer-rag-and-600gb-metadata.md) | `RAG`, `Metadata Tree`, `Class Balance`, `BBox Ratio` |
| **EP.02** | 6 ~ 7주차 | 디스크가 없으면 RAM으로 — 인메모리 스트리밍 데이터로더 & ResNet-18 MPS<br>*No Local Disk? In-Memory Streaming Dataloader & ResNet-18 on Apple MPS* | [🇰🇷 KR](./episodes/ep02-inmemory-streaming-and-resnet18.md) · [🇺🇸 EN](./episodes/en/ep02-inmemory-streaming-and-resnet18.md) | `io.BytesIO`, `Transfer Learning`, `ResNet-18`, `MPS` |
| **EP.03** | 8주차 | 2-Stage 하이브리드 VLM 설계 & 기본 모델 80% 답변 거부와 환각<br>*Beyond Classification: 2-Stage Hybrid VLM & The 80% Zero-Shot Refusal Shock* | [🇰🇷 KR](./episodes/ep03-hybrid-vlm-pipeline-and-refusal.md) · [🇺🇸 EN](./episodes/en/ep03-hybrid-vlm-pipeline-and-refusal.md) | `2-Stage VLM`, `Zero-Shot Refusal`, `Hallucination` |
| **EP.04** | 8 ~ 9주차 | 4.2MB 어댑터의 기적 — LoRA 파인튜닝과 Prompt Loss Masking (`-100`)<br>*The 4.2MB Miracle: LoRA Fine-Tuning & Prompt Loss Masking (`labels = -100`)* | [🇰🇷 KR](./episodes/ep04-lora-4mb-and-prompt-loss-masking.md) · [🇺🇸 EN](./episodes/en/ep04-lora-4mb-and-prompt-loss-masking.md) | `PEFT LoRA`, `Low-Rank Matrix`, `Prompt Loss Masking` |
| **EP.05** | 9 ~ 10주차 | 8:1:1 누수 0건 · 2×2 Ablation · LoRA Rank 4/8/16 정량 비교<br>*Zero-Leakage 8:1:1 Split, 2×2 Ablation Proof & LoRA Rank 4/8/16 Sweep* | [🇰🇷 KR](./episodes/ep05-zero-leakage-ablation-and-rank-sweep.md) · [🇺🇸 EN](./episodes/en/ep05-zero-leakage-ablation-and-rank-sweep.md) | `Group-ID Isolation`, `Prompt Diet`, `2×2 Ablation` |
| **EP.06** | 11주차 | 피드백 4대 과제 전수 검증 — Rank 32 과적합 · BBox 강건성 · Full FT OOM<br>*Rank 32 Overfitting Reversal, BBox Robustness & Full Fine-Tuning 24GB OOM* | [🇰🇷 KR](./episodes/ep06-rank32-robustness-and-full-ft-oom.md) · [🇺🇸 EN](./episodes/en/ep06-rank32-robustness-and-full-ft-oom.md) | `Overfitting Loop`, `BBox Perturbation`, `Adafactor OOM` |
| **EP.07** | 12 ~ 13주차 | 13배 스케일업(1,300장) & DAPT → SFT — 3대 결함 0.0% 박멸과 2B 한계<br>*13× Scale-Up (1,300 Images) & DAPT → SFT: Zeroing Out All 3 Major Defects* | [🇰🇷 KR](./episodes/ep07-scaleup-1300-dapt-and-hallucination-zero.md) · [🇺🇸 EN](./episodes/en/ep07-scaleup-1300-dapt-and-hallucination-zero.md) | `DAPT`, `Visual-Matched vs Text-Only`, `Greedy Decoding` |
| **EP.08** | 14주차 전반 | FP16 YOLO · 픽셀 가림 74.8% 감사 · 충격의 Image OFF 역전 & 4-bit 붕괴<br>*FP16 YOLO, 74.8% Pixel Occlusion Audit, The Image-OFF Reversal & 4-bit Collapse* | [🇰🇷 KR](./episodes/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) · [🇺🇸 EN](./episodes/en/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | `FP16`, `Modality Collapse`, `4-bit NF4 QLoRA` |
| **EP.09** | 14주차 후반 | 반전: "VLM이 졌다면 LoRA를 잘못 걸었던 거 아닐까?" — 4가지 결함 자체 감사<br>*Plot Twist: "Did You Fine-Tune LoRA Wrong?" — Self-Auditing 4 Hidden Flaws* | [🇰🇷 KR](./episodes/ep09-ceo-critique-and-self-audit.md) · [🇺🇸 EN](./episodes/en/ep09-ceo-critique-and-self-audit.md) | `Frozen ViT/Merger`, `Visual Shortcut`, `Modality Dropout` |
| **EP.10** | 15 ~ 16주차 | `transformers 4.46.3` 소스 패치 — ViT Checkpointing으로 VRAM 23.5 → 10.5GB<br>*Patching Missing ViT Gradient Checkpointing in `transformers 4.46.3` (-55.2% VRAM)* | [🇰🇷 KR](./episodes/ep10-vit-gradient-checkpointing-oom-patch.md) · [🇺🇸 EN](./episodes/en/ep10-vit-gradient-checkpointing-oom-patch.md) | `ViT`, `Activation Memory`, `Gradient Checkpointing`, `Autograd` |
| **EP.11** | 최종 결판 | Full Multimodal LoRA VLM vs 동급 All-Linear Pure LLM 최종 성적표<br>*Final Showdown: Full Multimodal LoRA VLM vs. Fair All-Linear Pure LLM* | *In Progress* | `High-Conf Override (89.7%)`, `Vision-Only 150` |

---

## Author

- **Taehyeon Shin** — Computer Science Undergraduate, Handong Global University
- GitHub: [@shintaehyeon](https://github.com/shintaehyeon)

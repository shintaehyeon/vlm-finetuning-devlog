# VLM Fine-Tuning Engineering Devlog Series (Summer Break → Week 16)

> **컴퓨터공학 전공생이 여름방학부터 16주차까지 ML · CV · DL 실전 트러블슈팅을 직접 부딪히며 기록한 멀티모달 AI 풀 연재 시리즈**  
> **Project**: **MYSTIC** — 농작물 병해충 진단 및 방제 멀티모달 AI 파이프라인 (`ResNet-18` → `YOLOv8` + `Qwen2-VL` / `Qwen2.5`)  
> **Stack**: `PyTorch 2.4` · `transformers 4.46.3` · `peft 0.13.2` · `bitsandbytes 0.43.3` · `YOLOv8 Large (FP16)` · `NVIDIA RTX 3090 (24GB)` · `Apple Metal MPS`

---

## Complete Series Roadmap (방학 ~ 16주차 전체 연재 목차)

| Episode | Period | Title | Core CS / ML / DL Concepts | Status |
| :---: | :---: | :--- | :--- | :---: |
| **EP.01** | 방학 ~ 6주차 | [RAG 프로토타입에서 600GB·197,904건 메타데이터 트리 전수 분석까지](./episodes/ep01-summer-rag-and-600gb-metadata.md) | `RAG`, `Metadata Tree`, `Class Balance`, `BBox Area Ratio` | **Published** |
| **EP.02** | 6 ~ 7주차 | [디스크가 없으면 RAM으로 — 인메모리 스트리밍 데이터로더 & ResNet-18 MPS 학습](./episodes/ep02-inmemory-streaming-and-resnet18.md) | `io.BytesIO Streaming`, `Transfer Learning`, `ResNet-18`, `Apple MPS` | **Published** |
| **EP.03** | 8주차 | [단순 분류를 넘어 2-Stage 하이브리드 VLM으로 — 기본 모델 80% 답변 거부와 환각](./episodes/ep03-hybrid-vlm-pipeline-and-refusal.md) | `2-Stage Multimodal Pipeline`, `Zero-Shot Refusal`, `Hallucination`, `3-Stage Schema` | **Published** |
| **EP.04** | 8 ~ 9주차 | [4.2MB 어댑터의 기적 — LoRA 파인튜닝과 Prompt Loss Masking (`labels = -100`)](./episodes/ep04-lora-4mb-and-prompt-loss-masking.md) | `PEFT LoRA`, `Low-Rank Matrix`, `Prompt Loss Masking`, `Causal LM Loss` | **Published** |
| **EP.05** | 9 ~ 10주차 | ["VLM이 진짜 사진을 본 게 맞아?" — 8:1:1 누수 0건 · 2×2 Ablation · Rank 4/8/16](./episodes/ep05-zero-leakage-ablation-and-rank-sweep.md) | `Group-ID Isolation`, `Data Leakage = 0`, `Prompt Diet`, `2×2 Ablation`, `LoRA Rank Sweep` | **Published** |
| **EP.06** | 11주차 | [피드백 4대 과제 전수 검증 — Rank 32 과적합 반전 · BBox 강건성 · Full FT 24GB OOM](./episodes/ep06-rank32-robustness-and-full-ft-oom.md) | `Overfitting Loop`, `BBox Perturbation`, `Full Fine-Tuning OOM`, `Adafactor` | **Published** |
| **EP.07** | 12 ~ 13주차 | [13배 스케일업(1,300장) & DAPT → SFT — 3대 결함 0.0% 박멸과 2B 언어 한계](./episodes/ep07-scaleup-1300-dapt-and-hallucination-zero.md) | `DAPT (Domain-Adaptive Pretraining)`, `Visual-Matched vs Text-Only`, `Deterministic Decoding` | **Published** |
| **EP.08** | 14주차 전반 | [FP16 YOLO · 픽셀 가림 74.8% 감사 · 충격의 Image OFF 역전 & 4-bit 붕괴 (2B/7B)](./episodes/ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | `FP16 Quantization`, `Post-Resize Alignment`, `Modality Collapse`, `4-bit NF4 QLoRA` | **Published** |
| **EP.09** | 14주차 후반 | [반전: "VLM이 졌다면 LoRA를 잘못 걸었던 거 아닐까?" — 내 코드의 4가지 결함 자체 감사](./episodes/ep09-ceo-critique-and-self-audit.md) | `Frozen ViT/Merger/MLP`, `Visual Shortcut`, `Modality Dropout`, `False-Override Audit` | **Published** |
| **EP.10** | 15 ~ 16주차 | [`transformers 4.46.3` 소스 패치 — ViT Gradient Checkpointing으로 VRAM 23.5GB → 10.5GB](./episodes/ep10-vit-gradient-checkpointing-oom-patch.md) | `ViT`, `Activation Memory`, `Gradient Checkpointing O(L)->O(1)`, `Autograd Gradient Flow` | **Published** |
| **EP.11** | 최종 결판 | Full Multimodal LoRA VLM vs 동급 All-Linear Pure LLM — 6대 교차검증 최종 성적표 | `Full Multimodal vs Pure LLM`, `High-Conf Override (89.7%)`, `Vision-Only 150` | *In Progress* |

---

## Why This Series?

딥러닝 교과서만 보면 추상적인 개념들(`Data Leakage`, `Prompt Loss Masking`, `Modality Collapse`, `Activation Memory`, `Gradient Checkpointing`, `NF4 Quantization`)이 실제 프로젝트에서 **어떤 버그와 반전으로 나타나는지**, 그리고 **실측 데이터와 컴퓨터공학 원리로 어떻게 끝까지 검증해 나갔는지** 매 주차 실제 수치·아키텍처 도식·코드·영문 용어 치트시트와 함께 정리했습니다.

---

## Author

- **Taehyeon Shin** — Computer Science Undergraduate, Handong Global University
- GitHub: [@shintaehyeon](https://github.com/shintaehyeon)

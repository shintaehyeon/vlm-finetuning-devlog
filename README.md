# VLM Fine-Tuning Engineering Devlog Series

> **컴퓨터공학 전공생이 ML/CV/DL 실전 트러블슈팅을 직접 부딪히며 기록하는 멀티모달 VLM 파인튜닝 연재 시리즈**  
> Project: **MYSTIC** — 농작물 병해충 진단 및 방제 멀티모달 AI (`YOLOv8` + `Qwen2-VL` / `Qwen2.5`)  
> Environment: Single `NVIDIA RTX 3090 (24GB)` · `PyTorch 2.4` · `transformers 4.46.3` · `peft 0.13.2` · `bitsandbytes 0.43.3`

---

## Series Roadmap

| Episode | Topic | Key Technical Concepts | Status |
| :---: | :--- | :--- | :---: |
| **EP.01** | [Qwen2-VL Full Multimodal QLoRA에서 OOM(23.5GB)을 10.5GB로 줄인 기록](./episodes/ep01-vit-gradient-checkpointing-oom.md) | `ViT`, `Activation Memory`, `Gradient Checkpointing`, `Autograd`, `Gradient Flow Audit` | **Published** |
| **EP.02** | Full Multimodal LoRA vs Pure LLM — Vision Encoder와 Merger까지 해동하면 VLM이 이길까? | `Modality Collapse`, `Modality Dropout`, `Dual-View Crop`, `Controlled Ablation` | *Upcoming* |
| **EP.03** | FP16 양자화 YOLO + 4-bit NF4 QLoRA 실전 추론 파이프라인 검증 | `FP16 vs FP32`, `NF4 Double Quantization`, `False-Override Audit` | *Upcoming* |

---

## Why This Series?

딥러닝 이론 교과서만 볼 때는 추상적으로 느껴지는 개념(`Activation Memory`, `Backpropagation`, `Gradient Checkpointing`, `Autograd Graph`, `LoRA Target Modules`)들이 실제 **24GB 단일 GPU 위에서 7B 멀티모달 모델(VLM)** 을 학습시킬 때 어떤 에러로 터지고, 컴퓨터공학 기초 원리(**Time–Space Trade-off**, **Computational Graph**)로 어떻게 해결되는지 **실제 코드와 실측 수치**로 기록합니다.

---

## Author

- **Taehyeon Shin** (Handong Global University, Computer Science Capstone Design)
- GitHub: [@shintaehyeon](https://github.com/shintaehyeon)

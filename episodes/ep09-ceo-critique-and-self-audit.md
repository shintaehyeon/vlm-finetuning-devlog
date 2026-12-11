# [EP.09] 반전: "VLM이 졌다면 네가 LoRA를 잘못 걸었던 거 아닐까?" — 내 코드의 4가지 결함 자체 감사

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep09-ceo-critique-and-self-audit.md)** | 📚 [전체 목차](../README.md)

> **Period**: 14주차 후반  
> **TL;DR**  
> *"VLM은 `[이미지 + 텍스트]`로 순수 LLM(`[텍스트]`)보다 정보가 엄격하게 더 많은데, 순수 LLM에게 졌다면 LoRA 파인튜닝 설계가 잘못된 게 아닌가?"* 라는 산업계 실무 전문가의 날카로운 지적을 받고 내 기존 코드를 냉정하게 감사했습니다. 그 결과 **① Vision/Merger/MLP 100% 동결, ② 98.9% Visual Shortcut 데이터 편향, ③ 시스템 프롬프트 비대칭, ④ 오탐 평가 치팅 가능성** 등 4가지 구조적 빈틈을 찾아내어 완벽 교차검증 실험(`Exp 8`)을 재설계했습니다.

---

## 1. 논리의 급소를 찌른 단 한 마디

EP.08의 2B/3B/7B 실험 결과표를 들고 "VLM을 버리고 순수 LLM으로 가는 근거"를 설명하던 미팅에서, 실무 멘토가 가장 본질적인 반론을 던졌습니다:

> **"정보 이론적으로 VLM은 `[이미지 + YOLO 텍스트]`를 다 받고, 순수 LLM은 `[YOLO 텍스트]`만 받잖아. 정보가 더 많은 VLM이 오히려 졌다면, VLM이 필요 없는 게 아니라 네가 VLM LoRA 파인튜닝을 잘못한 거 아닐까?"**

맞는 말이었습니다. 내 결론을 방어하기 전에, **"내가 정말 VLM에게 공정한 최선을 다해 학습시켰는가?"** 를 기존 코드(`exp2`, `exp6`, `exp7`)에서 한 줄씩 뜯어보며 자체 감사(Self-Audit)를 진행했습니다.

---

## 2. 자체 감사로 드러난 기존 코드의 4가지 진짜 결함

### 결함 ①: 눈(ViT)과 연결층(Merger)을 100% 얼려놓고 시험을 봤다
기존 코드의 PEFT 설정은 단 한 줄이었습니다:
```python
target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]  # ❌ LLM Attention만!
```
이 설정 때문에 `Qwen2-VL` 내부의 핵심 시각 모듈들은 **학습 파라미터가 0개(100% Frozen)** 였습니다:
- **Vision Encoder (`visual.blocks.0..31`: `qkv, proj, fc1, fc2`)**: **0% 학습** (한국 농작물 초소형 해충 시각 특징을 전혀 배우지 못함)
- **Multimodal Merger (`visual.merger.mlp.0`, `mlp.2`)**: **0% 학습** (시각 특징을 한국어 해충 개념 공간에 정렬하지 못함)
- **LLM MLP (`gate_proj, up_proj, down_proj`)**: **0% 학습**

### 결함 ②: 학습 데이터 98.9%가 "사진 보지 말고 텍스트만 베껴라"를 가르쳤다
- `Train 1,000건` 중 **989건(`98.9%`)** 에 이미 정확한 FP16 YOLO 해충명이 텍스트로 들어 있었습니다.
- 경사하강법(Gradient Descent) 입장에서 어려운 픽셀을 해석하는 것보다 98.9% 맞는 YOLO 텍스트를 복사하는 것이 Loss를 훨씬 빠르게 0으로 떨어뜨리는 **지름길(Visual Shortcut)** 입니다.
- 학습 중에 한 번도 **YOLO 없이 사진만 보는 훈련(Modality Dropout)** 이나 **틀린 YOLO를 사진으로 고치는 훈련(Misdetection Self-Correction)** 을 시키지 않았으니, 테스트 때 오탐 교정률이 `0.0%` 나온 것은 어쩌면 당연한 결과였습니다!

### 결함 ③: 코드 감사 중 숨어 있던 '시스템 프롬프트 비대칭' 포착
기존 `exp7` 코드를 라인 단위로 대조하다 보니, 순수 LLM(`Qwen2.5-7B`)에는 `"반드시 자연스러운 한국어로만 답변하세요."` 시스템 프롬프트가 들어가 있었지만 `Qwen2-VL`에는 기본 시스템 프롬프트만 들어가 있던 미세한 비대칭성을 발견했습니다.

### 결함 ④: 오탐 교정 학습 시 '신뢰도 숫자 치팅' & '정상 오기각(False-Override)' 함정
- 만약 오탐 학습 샘플에만 낮은 신뢰도(`58%`)를 주면, 모델이 사진을 보는 대신 **"신뢰도 숫자가 60% 미만이면 YOLO를 무시하라"** 는 가짜 규칙으로 치팅할 수 있습니다!
- 또한 오탐 교정을 과하게 학습하면, 반대로 **YOLO가 맞춘 99.3% 정상 케이스를 VLM이 괜히 뒤집어 틀려버리는 부작용(False-Override)** 이 생길 수 있습니다.

---

## 3. 허점 0% 재검증 아키텍처 설계 (`Exp 8`)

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

- **공정성(Fair Parity)**: VLM만 업그레이드하면 반칙이므로, **동일 백본 `Image OFF` 대조군과 `Pure LLM (3B/7B)`도 똑같이 `all-linear` LoRA(Attn + MLP 7종), 동일 `lr=5e-5`, 동일 Epoch, Best-Val-Loss 체크포인트, 100% 동일한 한국어 시스템 프롬프트**로 함께 업그레이드했습니다!

이제 이 완벽한 설계를 GPU에 올리려는 순간, **라이브러리 내부 소스까지 뜯어야 했던 진짜 딥러닝 엔지니어링 트러블슈팅(EP.10)** 이 터졌습니다.

---

## 4. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **Visual Shortcut Learning** | 멀티모달 모델이 시각 특징 대신 쉬운 텍스트 힌트만 복사해 Loss를 줄이는 지름길 학습 현상 |
| **Modality Dropout** | 학습 중 일정 확률로 특정 입력 채널(예: 텍스트 힌트)을 강제로 제거해 모델이 나머지 채널(이미지)을 반드시 활용하게 만드는 정규화 기법 |
| **False-Override Rate** | 상위 모델(YOLO)이 올바르게 맞춘 케이스를 하위 모델(VLM)이 잘못 뒤집어 오답으로 만드는 부작용 비율 |
| **Fair Parity (Controlled Baseline)** | 제안 기법의 하이퍼파라미터·용량을 올릴 때 비교 대조군도 동일하게 업그레이드해 공정성을 유지하는 실험 원칙 |

---

> **Prev**: [EP.08 — FP16 YOLO · 픽셀 가림 감사 · VLM vs LLM](./ep08-fp16-yolo-bbox-occlusion-and-vlm-vs-llm.md) | **Next**: [EP.10 — `transformers 4.46.3` 소스 패치: ViT Gradient Checkpointing으로 VRAM 23.5GB → 10.5GB](./ep10-vit-gradient-checkpointing-oom-patch.md)

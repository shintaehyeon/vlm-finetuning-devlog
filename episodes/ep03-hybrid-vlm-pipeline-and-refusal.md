# [EP.03] 단순 분류를 넘어 2-Stage 하이브리드 VLM으로 — 기본 모델 80% 답변 거부와 환각

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep03-hybrid-vlm-pipeline-and-refusal.md)** | 📚 [전체 목차](../README.md)

> **Period**: 8주차  
> **TL;DR**  
> 단일 분류기(`ResNet-18`)의 한계를 넘기 위해 **Stage 1 객체 탐지(`YOLO`) + Stage 2 시각-언어 모델(`Qwen2-VL-2B-Instruct`)** 의 2-Stage 하이브리드 파이프라인을 설계했습니다. 하지만 사전학습된 기본 VLM에 Zero-Shot 프롬프트만 적용해 테스트한 결과 **답변 거부율 80% · 3단계 서식 준수율 0% · 심각한 도메인 환각**이 터지며, 프롬프트 엔지니어링만으로는 특화 도메인 문제를 풀 수 없음을 확인했습니다.

---

## 1. 2-Stage 하이브리드 멀티모달 파이프라인 설계

팀 내 역할을 3단계로 명확히 분리해 엔드투엔드 파이프라인을 설계했습니다:

```mermaid
flowchart LR
    RAW["Field Crop Image"] --> S1["Stage 1: Object Detector (YOLO)<br/>Class, Confidence, Count, BBox"]
    S1 --> BRIDGE["Prompt & Visual Bridge<br/>Dynamic Template (Single / Cluster / Normal)"]
    RAW --> BRIDGE
    BRIDGE --> S2["Stage 2: Compact VLM (Qwen2-VL-2B)<br/>3-Stage Structured Report"]
    S2 --> S3["Stage 3: Automated Evaluation<br/>Rubric & Blind A/B Testing"]
```

- **Stage 1 (Object Detection)**: 대규모 데이터로 학습된 `YOLO`가 이미지 내 미세 해충의 클래스·위치(BBox)·신뢰도·개체 수를 밀리초 단위로 포착.
- **Stage 2 (Multimodal Reasoning — 내 담당)**: 경량 오픈소스 VLM(`Qwen2-VL-2B-Instruct`, 약 22억 파라미터)이 이미지와 Stage 1 단서를 종합해 반드시 아래 **3단계 표준 리포트 스키마**로 출력:
  1. `[진단 결과]` — 해충명 및 발생 상태 판별
  2. `[피해 증상]` — 작물 부위별 피해 메커니즘 설명
  3. `[권장 방제법]` — 농촌진흥청(NCPMS) 기준 적기·교호살포 방제 가이드

---

## 2. Zero-Shot Baseline의 배신: 80% 답변 거부와 환각

파이프라인 배선을 연결한 뒤, 파인튜닝 없이 사전학습된 기본 `Qwen2-VL-2B-Instruct` 모델에 정성껏 깎은 프롬프트를 넣어 첫 Baseline 평가를 돌렸습니다. 결과는 참담했습니다:

| 평가 지표 (Baseline Zero-Shot `Qwen2-VL-2B`) | 실측 결과 | 현장 문제점 |
| :--- | :---: | :--- |
| **답변 거부율 (Refusal Rate)** | **80.0%** | *"죄송합니다. 저는 사진을 분석해 진단할 수 없습니다. 전문가에게 문의하세요."* |
| **3단계 리포트 서식 준수율** | **0.0%** | 요구한 `[진단 결과]/[피해 증상]/[권장 방제법]` 구조 완전 무시 |
| **도메인 환각 (Hallucination)** | **심각** | 답변을 내놓은 20%에서도 농업과 무관한 엉뚱한 어휘 생성 |

### 원인 분석
범용 인터넷 데이터로 사전학습(Pre-training)되고 일반 안전 정렬(RLHF Safety Alignment)을 거친 2B 경량 모델은 **한국 농작물 해충 20종의 미세 시각 패턴과 전문 방제 지식 분포 밖에(Out-of-Distribution)** 있었습니다. 불확실성이 높아지자 모델의 Safety Alignment가 작동해 일괄 답변을 거부하거나 범용 문장으로 횡설수설한 것입니다.

---

## 3. 정답지가 없다면 직접 만든다: 도메인 그라운드 트루스(Ground Truth) 구축

EP.01에서 확인했듯 AI Hub 원천 데이터에는 서술형 처방 정답지가 0글자였습니다. 파인튜닝을 위해 **농촌진흥청(NCPMS) 공식 병해충 지침서**를 일일이 대조하며, 모든 정답 샘플이 정확히 `[진단 결과] → [피해 증상] → [권장 방제법]` 구조를 따르는 **도메인 특화 멀티모달 SFT 데이터셋**을 직접 구축했습니다.

> **핵심 교훈**: 프롬프트 엔지니어링은 모델이 이미 알고 있는 지식을 꺼내는 기술이지, 모델이 아예 모르는 특화 도메인 지식과 엄격한 출력 형식을 주입하는 대체재가 될 수 없습니다. **Supervised Fine-Tuning(SFT)** 이 필수였습니다.

---

## 4. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **VLM (Vision-Language Model)** | 이미지(Vision)와 텍스트(Language)를 동시에 입력받아 자연어로 추론·생성하는 멀티모달 신경망 |
| **Zero-Shot Prompting** | 추가 가중치 학습 없이 프롬프트 지시문만으로 사전학습 모델에게 새 태스크를 수행시키는 방식 |
| **Hallucination (환각)** | 입력 데이터나 사실 근거 없이 그럴듯하지만 틀린 정보·무관한 단어를 생성하는 현상 |
| **Safety Refusal** | 모델이 불확실하거나 전문 진단 영역으로 판단한 질의에 안전장치로 답변 자체를 거부하는 동작 |
| **OOD (Out-of-Distribution)** | 모델의 사전학습 데이터 분포에서 크게 벗어난 새로운 도메인/입력 데이터 |

---

> **Prev**: [EP.02 — 인메모리 스트리밍 & ResNet-18](./ep02-inmemory-streaming-and-resnet18.md) | **Next**: [EP.04 — 4.2MB 어댑터의 기적: LoRA와 Prompt Loss Masking](./ep04-lora-4mb-and-prompt-loss-masking.md)

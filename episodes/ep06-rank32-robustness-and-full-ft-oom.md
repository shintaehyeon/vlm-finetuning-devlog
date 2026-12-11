# [EP.06] 피드백 4대 과제 전수 검증 — Rank 32 과적합 반전 · BBox 강건성 · Full FT 24GB OOM 실측

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep06-rank32-robustness-and-full-ft-oom.md)** | 📚 [전체 목차](../README.md)

> **Period**: 11주차  
> **TL;DR**  
> 10주차 발표 직후 받은 4가지 핵심 질문(**① Rank 32까지 늘리면 더 좋나? ② YOLO 박스가 틀어져도 VLM이 버티나? ③ Full Fine-Tuning은 24GB GPU에서 안 되나? ④ 100장 Toy 데이터 탈출**)을 RTX 3090(24GB)에서 직접 실측 검증했습니다. **Rank 32의 "수치 최저 vs 생성 붕괴" 반전**, **Full Fine-Tuning 23.66GB 실제 OOM 로그**, 그리고 **정답 데이터 내부의 좌표 오염 발견**까지 — 정량 지표 뒤에 숨은 실전 함정들을 모두 캐낸 주차였습니다.

---

## 1. 실험 ①: `LoRA Rank 32` 추가 실측 — Validation Loss 최저의 배신

10주차에서 `Rank 4 → 8 → 16`으로 갈수록 Validation Loss가 계속 내려가자 자연스럽게 *"그럼 Rank 32를 쓰면 더 좋아지지 않을까?"* 라는 질문이 나왔습니다. 직접 학습(`4.36M params`, 전체의 `0.20%`) 후 Unseen Test 10종을 전수 열어보았습니다.

| LoRA Rank | 학습 파라미터 | Validation Loss | Peak VRAM | 실제 생성 텍스트 감사 결과 |
| :---: | :---: | :---: | :---: | :--- |
| Rank 4 | `0.025%` | `1.6474` | `10.30 GB` | 표현력 부족, 일부 중복 |
| Rank 8 | `0.049%` | `1.5189` | `10.31 GB` | 안정적 |
| **★ Rank 16** | **`0.099%`** | `1.4223` | `10.33 GB` | **수렴성과 생성 안정성의 진정한 Sweet Spot** |
| **Rank 32** | `0.200%` | **`1.2882` (최저)** | `10.36 GB` | **⚠️ 붕괴: 무한 반복 루프 + 도메인 무관 어휘('떡볶이') 환각 발생!** |

### CS/ML 핵심 교훈: Loss만 보면 속는다
80장 소량 학습 데이터에 어댑터 용량(`Rank 32`)을 과도하게 키우자, 모델은 Validation Loss는 낮추면서도 실제 Autoregressive Decoding 시 **반복 루프(Degenerate Repetition Loop)** 와 **Out-of-Domain 환각**을 일으키는 전형적인 **과적합(Overfitting)** 징후를 보였습니다. **정량 Loss와 생성 원문 전수 검수는 반드시 함께 가야 합니다.**

---

## 2. 실험 ②: BBox 노이즈 강건성(Perturbation Robustness) 5조건 실측

현장 조명이나 가림 때문에 Stage-1 YOLO 박스가 흔들렸을 때 VLM이 어떻게 반응하는지 **5가지 조건 × 10종 = 50건**을 실측했습니다:
- 조건: `No Box (원본)` / `Clean BBox` / `Shift (+25% 위치 밀림)` / `Shrink (50% 크기 축소)` / `Wrong Box (엉뚱한 위치)`
- **발견 1**: 전 조건 진단 정확도 `100%`, 거부율 `0%`를 유지하며 박스가 해충 근처에만 있어도 3단 서식 준수율이 `90~100%`로 안정적이었습니다.
- **발견 2 (치명적 데이터 결함 포착!)**: 이 실험의 생성 원문을 뜯어보다 **2가지 숨겨진 버그**를 동시에 찾아냈습니다:
  1. **Train-Test Visual Mismatch**: 학습 때는 박스 없는 원본 이미지로 학습하고, 테스트 때만 빨간 박스를 그려 넣어 분포 불일치가 존재했음.
  2. **Ground Truth 좌표 오염**: 기존 80장 정답 라벨 문자열 내부에 좌표 표기가 남아 있어, 입력 프롬프트에서 좌표를 뺐는데도 모델이 출력에 **가짜 좌표 `[x=0.xxx...]`** 를 환각처럼 뱉어내고 있었음!

---

## 3. 실험 ③: Full Fine-Tuning(22억 파라미터 100% 학습) 24GB GPU 한계 실측

*"2B 모델이면 굳이 LoRA 말고 전체 가중치를 다 학습(Full Fine-Tuning)해도 되지 않나?"* 라는 질문에 추측 대신 **RTX 3090 (24GB) 실측 에러 로그**로 답했습니다.

| 시도 단계 | 최적화 구성 | 결과 | Peak VRAM |
| :--- | :--- | :---: | :---: |
| **Phase A** | 표준 `AdamW` (LoRA와 동일 옵티마이저) | 첫 짧은 1 Step만에 **21.55 GB** 육박 | `21,551 MB` |
| **Phase B** | 학계 표준 메모리 최적화 (**`Gradient Checkpointing + Adafactor`**) | **실제 `CUDA Out Of Memory` 크래시!** | **`23.66 GiB / 23.69 GiB`** |
| **비교: LoRA r=16** | `AdamW` + PEFT LoRA | **여유롭게 완주 (16GB GPU 배포 가능)** | **`10.33 GB`** |

```text
CUDA out of memory. Tried to allocate 120.00 MiB.
GPU 0 has a total capacity of 23.69 GiB of which 11.88 MiB is free.
Including non-PyTorch memory, this process has 23.66 GiB memory in use.
```

---

## 4. 100장 Toy Sample 탈출: 1,300장 클린 파이프라인 & 440종 비반복 처방 풀 설계

발견한 모든 데이터 결함을 뿌리 뽑기 위해 다음 주차 대규모 스케일업 기반을 완성했습니다:
- **1,300장 Group ID 100% 격리 스캔**: AI Hub 91,827장 풀에서 촬영 그룹이 단 1건도 겹치지 않는 `Train 1,000 / Val 150 / Test 150` 추출기 완성.
- **440종 클린 처방 풀 구축**: 농촌진흥청(NCPMS) 가이드라인 기반 `22개 클래스 × 4가지 심각도 × 5가지 문장 변주 = 440개` 처방 풀을 생성하고 **3단 포맷 100% · 좌표 문자열 0건** 자동 검증 통과.

---

## 5. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **Overfitting (과적합)** | 학습 데이터에 모델 용량이 지나치게 맞춰져 Loss는 낮아지지만 실제 미학습 데이터에서 환각·반복 등 일반화 실패가 나는 현상 |
| **Train-Test Distribution Mismatch** | 학습 입력 분포(원본 이미지)와 평가 입력 분포(박스 합성 이미지)가 서로 달라 발생하는 성능 왜곡 |
| **Full Fine-Tuning** | 사전학습 모델의 파라미터 100% 전체를 업데이트하는 학습 방식 (Optimizer State 포함 막대한 VRAM 소요) |
| **Adafactor** | `AdamW`의 2차 모멘트 행렬 저장 비용을 행/열 분해(Factorization)로 근사해 메모리를 줄이는 옵티마이저 |

---

> **Prev**: [EP.05 — 8:1:1 격리 · 2×2 Ablation · Rank 4/8/16](./ep05-zero-leakage-ablation-and-rank-sweep.md) | **Next**: [EP.07 — 13배 스케일업(1,300장) & DAPT → SFT: 3대 결함 0.0% 박멸](./ep07-scaleup-1300-dapt-and-hallucination-zero.md)

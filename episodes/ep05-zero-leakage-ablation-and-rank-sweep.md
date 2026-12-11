# [EP.05] "VLM이 진짜 사진을 본 게 맞아?" — 8:1:1 누수 0건 · 2×2 Ablation · LoRA Rank 4/8/16 완주

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep05-zero-leakage-ablation-and-rank-sweep.md)** | 📚 [전체 목차](../README.md)

> **Period**: 9 ~ 10주차  
> **TL;DR**  
> 주간 리뷰에서 받은 3가지 핵심 질문(**① 왜 8:1:1 분할이 아닌가? ② VLM이 진짜 사진을 보는가, 좌표 숫자는 왜 넣었나? ③ 왜 Rank 8인가?**)에 답하기 위해, **Group ID 격리(데이터 누수 0건) `8:1:1` 재분할 + 좌표 노이즈 제거(Prompt Diet) + `2×2 Ablation` + `LoRA Rank 4 vs 8 vs 16` 정량 비교**를 완주했습니다.

---

## 1. 주간 리뷰의 3가지 송곳 질문

"거부율 0%, 서식 100%!"를 발표했지만 연구 리뷰에서 바로 3가지 본질적 질문이 돌아왔습니다:
1. **실험 위생(Experimental Hygiene)**: *"데이터 분할은 학계 표준 `8:1:1` (Train / Val / Unseen Test)로 나누고, 같은 개체 연속 촬영본이 섞이는 누수(Data Leakage)를 막아라."*
2. **인과 검증(Ablation) & 프롬프트 설계**: *"프롬프트에 YOLO 텍스트와 `[cx=0.492, cy=0.625...]` 숫자 좌표를 같이 넣었는데, 각 요소가 정말 필요한지 2×2 대조군으로 증명하라."*
3. **하이퍼파라미터 근거**: *"왜 하필 `Rank 8`인가? `Rank 4`, `Rank 16`과 정량 비교하라."*

---

## 2. 데이터 파이프라인 재구축: Zero Data Leakage + Prompt Diet

- **Group ID 단위 `8:1:1` 격리 분할**: 동일 개체를 연속 촬영한 사진 그룹이 `Train(80%)`, `Val(10%)`, `Unseen Test(10%)` 사이에 단 1건도 겹치지 않도록 집합 교집합 검증(`assert len(train_groups & test_groups) == 0`)을 의무화했습니다.
- **프롬프트 다이어트 (Coordinate Stripper)**: 텍스트 디코더에게 무의미한 부동소수점 좌표 `[cx=0.492, cy=0.625, w=0.124, h=0.088]`를 입력 프롬프트에서 제거하고, 의미론적 클래스명과 신뢰도만 깔끔하게 남겼습니다.

---

## 3. 실험 ①: 2×2 대조군(Ablation Study) 결과

봉인된 Unseen Test 10종에 대해 `[Base VLM vs LoRA VLM] × [Image Only vs Image + Stage-1 Hint]` 4가지 조합을 전수 실측했습니다:

| 실험 조합 | 모델 | Stage-1 힌트 | 진단 성공 | 핵심 과학적 결론 |
| :---: | :---: | :---: | :---: | :--- |
| **Exp ①** | Base VLM | ❌ (Image Only) | `0 / 10 (0%)` | 10건 전수 답변 거부 |
| **Exp ②** | Base VLM | ✅ (Text Hint) | `0 / 10 (0%)` | 정답 힌트를 줘도 부정하거나 환각 → **LoRA 필수성 증명** |
| **Exp ③** | LoRA VLM | ❌ (Image Only) | 서식 100% / 오분류 | 3단 서식은 완벽하나 소량 학습 VLM 단독으로는 미세 해충 분류 불가 → **Stage-1 탐지기 필수성 증명** |
| **Exp ④ ★** | **LoRA VLM** | **✅ (좌표 제거 힌트)** | **`10 / 10 (100%)`** | **좌표 노이즈 없이도 10종 전수 완벽 진단 & 3단계 리포트 생성** |

---

## 4. 실험 ②: LoRA `Rank 4 vs Rank 8 vs Rank 16` 정량 비교

동일한 `8:1:1` 분할과 시드 위에서 어댑터 용량(Rank)을 4배까지 늘려가며 비교했습니다 (`Qwen2-VL-2B` Full Rank 차원 $d = 1,536$).

| LoRA Rank | 학습 파라미터 비율 | 어댑터 파일 크기 | **Validation Loss** | 학습 시간 | Peak VRAM | 정성 평가 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Rank 4** | `0.025%` | `2.1 MB` | `1.6474` | `~53s` | `10.30 GB` | 표현력 병목으로 일부 문구 중복 발생 |
| **Rank 8** | `0.049%` | `4.2 MB` | `1.5189` | `~53s` | `10.31 GB` | 안정적 3단계 리포트 생성 |
| **★ Rank 16** | **`0.099%`** | **`8.4 MB`** | **`1.4223` (최저)** | **`~53s`** | **`10.33 GB`** | **과적합 없이 최저 Loss, VRAM 차이 단 +29MB!** |

- Rank를 4배 키워도 Peak VRAM은 `10.30 → 10.33GB` (+29MB), 학습 시간은 53초대로 사실상 동일하면서 Validation Loss가 `1.6474 → 1.5189 → 1.4223`으로 단조 감소했습니다.

---

## 5. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **Data Leakage (데이터 누수)** | 평가(Test) 데이터의 정보나 유사 복제본이 학습(Train)에 유입되어 실력이 과대평가되는 치명적 실험 오류 |
| **Group-ID Stratified Split** | 동일 대상에서 찍힌 여러 이미지를 한 그룹으로 묶어 Train/Val/Test 간 절대 분리하는 분할 방식 |
| **Ablation Study (대조군 제거 실험)** | 시스템의 각 구성 요소를 하나씩 껐다 켜며 해당 요소의 순수 인과 기여도를 정량 검증하는 연구 방법론 |
| **LoRA Rank ($r$)** | 저순위 행렬 $B(d\times r), A(r\times k)$의 내부 병목 차원. 클수록 표현력이 커지지만 소량 데이터에서는 과적합 위험 증가 |

---

> **Prev**: [EP.04 — LoRA & Prompt Loss Masking](./ep04-lora-4mb-and-prompt-loss-masking.md) | **Next**: [EP.06 — Rank 32 과적합 반전 · BBox 5조건 강건성 · Full FT 24GB OOM 실측](./ep06-rank32-robustness-and-full-ft-oom.md)

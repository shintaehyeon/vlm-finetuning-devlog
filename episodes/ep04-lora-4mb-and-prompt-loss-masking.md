# [EP.04] 4.2MB 어댑터의 기적 — LoRA 파인튜닝과 Prompt Loss Masking (`labels = -100`)

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep04-lora-4mb-and-prompt-loss-masking.md)** | 📚 [전체 목차](../README.md)

> **Period**: 8 ~ 9주차  
> **TL;DR**  
> 22억 파라미터(`~4.4GB`) VLM 전체를 재학습(Full Fine-Tuning)하는 대신, 전체 가중치를 동결하고 Self-Attention에 저계수 행렬만 덧붙이는 **PEFT LoRA**(`Rank 8`, 학습 파라미터 **0.049% = 4.2MB**)를 적용했습니다. 여기에 입력 프롬프트 토큰을 손실 계산에서 제외하는 **`Prompt Loss Masking (labels = -100)`** 을 결합하자 단 2 Epochs(약 1분) 만에 **답변 거부율 `80% → 0%`, 3단계 서식 준수율 `0% → 100%`** 를 달성했습니다.

---

## 1. 왜 Full Fine-Tuning 대신 LoRA인가?

`Qwen2-VL-2B`의 원본 가중치 행렬 $W_0 \in \mathbb{R}^{d \times k}$ 전체를 소량 데이터로 업데이트하면 두 가지 문제가 발생합니다:
1. **VRAM 폭발**: 가중치 + Gradient + AdamW Optimizer State(1차/2차 모멘트)까지 합쳐 24GB GPU에서 쉽게 OOM이 발생합니다. *(실제 11주차 실험에서 OOM 실측 증명 → EP.06)*
2. **Catastrophic Forgetting (파괴적 망각)**: 소량 데이터로 전체 파라미터를 건드리면 원래 가지고 있던 한국어 문법과 범용 추론 능력까지 망가집니다.

### LoRA (Low-Rank Adaptation)의 수학적 원리
원본 가중치 $W_0$ 를 **동결(Freeze)** 하고, 가중치 변화량 $\Delta W$ 를 두 개의 얇은 행렬 $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$)의 곱으로 근사합니다:

$$h = W_0 x + \frac{\alpha}{r} (B A) x$$

- **초기화 트릭**: $A$ 는 가우시안 랜덤 초기화, $B$ 는 **0으로 초기화**하므로 학습 시작 시점($t=0$)에 $\Delta W = BA = 0$ 이 되어 사전학습 모델의 성능을 훼손하지 않고 부드럽게 출발합니다.
- `Rank r=8`, `q_proj`/`v_proj` 기준 학습 파라미터는 전체 22억 개 중 **약 109만 개(`0.049%`, 파일 크기 `4.2MB`)** 뿐입니다.

---

## 2. 결정적 돌파구: `Prompt Loss Masking (labels = -100)`

처음 SFT 루프를 돌렸을 때는 전체 시퀀스에 대해 Cross-Entropy Loss를 계산했기 때문에 수렴이 깔끔하지 않았습니다. 원인은 **Causal LM의 Next-Token Prediction 구조**에 있었습니다.

```text
[System Prompt + Image Tokens + YOLO Hint + User Question]  -->  [Assistant 3-Stage Report]
 \___________________ labels = -100 (MASKED!) ___________/        \____ Loss 계산 구간 ____/
```

모델이 배워야 할 것은 사용자의 질문 문구나 Stage 1 입력 텍스트를 외우는 것이 아니라, 오직 **Assistant가 새로 생성해야 할 3단계 진단·방제 리포트**뿐입니다. PyTorch `nn.CrossEntropyLoss`의 기본 `ignore_index = -100` 을 활용해 입력 토큰 구간의 라벨을 전부 `-100`으로 마스킹했습니다:

```python
full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

inputs = processor(text=[full_text], images=[img], padding=True, return_tensors="pt").to(device)
prompt_inputs = processor(text=[prompt_text], images=[img], padding=True, return_tensors="pt").to(device)

labels = inputs.input_ids.clone()
labels[:, :prompt_inputs.input_ids.shape[1]] = -100  # Prompt + Visual Tokens 100% 마스킹
inputs["labels"] = labels
```

---

## 3. Baseline vs LoRA + Loss Masking 실측 비교

| 지표 | Zero-Shot Baseline | **LoRA (r=8) + Prompt Loss Masking** | 변화 |
| :--- | :---: | :---: | :---: |
| **학습 파라미터 비율** | `0%` | **`0.049%` (4.2MB 어댑터)** | 초경량 플러그인 |
| **학습 소요 시간 (2 Epochs)** | — | **약 53초** | 초고속 수렴 |
| **답변 거부율 (Refusal Rate)** | `80.0%` | **`0.0%`** | **완전 해소** |
| **3단계 서식 준수율** | `0.0%` | **`100.0%`** | **완벽 고정** |

4.4GB 거대 모델을 단 **4.2MB 어댑터 파일 하나**로 도메인 전문가로 바꾼 순간이었습니다. 하지만 자신만만하게 들어간 주간 리뷰 미팅에서, "돌아가는 데모"와 "과학적 연구"의 차이를 깨닫는 직격탄을 맞게 됩니다.

---

## 4. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **PEFT (Parameter-Efficient Fine-Tuning)** | 전체 파라미터 중 극소수(0.05%~1%)만 학습해 메모리·연산 비용을 줄이는 파인튜닝 패러다임 |
| **LoRA (Low-Rank Adaptation)** | 동결된 가중치 행렬 옆에 저순위(Rank $r$) 분해 행렬 $BA$를 병렬로 추가해 학습하는 대표 PEFT 기법 |
| **Prompt Loss Masking (`-100`)** | 입력 프롬프트 구간의 라벨을 `ignore_index=-100`으로 마스킹해 오직 정답 생성 구간에만 Gradient를 집중시키는 기법 |
| **Catastrophic Forgetting** | 새 데이터를 과도하게 학습할 때 기존 사전학습 지식을 잃어버리는 현상 |
| **Causal LM (Next-Token Prediction)** | 이전 토큰들을 조건으로 다음 토큰의 확률 분포를 순차 예측하도록 학습되는 언어 모델 목적함수 |

---

> **Prev**: [EP.03 — 2-Stage VLM 설계와 80% 답변 거부](./ep03-hybrid-vlm-pipeline-and-refusal.md) | **Next**: [EP.05 — 8:1:1 누수 0건 · 2×2 Ablation · LoRA Rank 4/8/16 완주](./ep05-zero-leakage-ablation-and-rank-sweep.md)

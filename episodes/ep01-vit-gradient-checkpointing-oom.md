# [EP.01] Qwen2-VL Full Multimodal QLoRA에서 OOM(23.5GB)을 10.5GB로 줄인 기록

> **TL;DR**  
> `Qwen2-VL-7B-Instruct`에 **Vision Encoder(ViT) + Multimodal Merger + LLM 전체 Linear 레이어**를 모두 학습하는 **Full Multimodal QLoRA**와 **Dual-View(원본 + 확대 크롭 2장 입력)** 를 적용하자, 단일 RTX 3090(24GB)에서 **`23.53GB`로 CUDA OOM**이 발생했습니다.  
> `transformers 4.46.3` 소스를 직접 추적한 결과 **LLM Decoder에만 Gradient Checkpointing이 적용되어 있고 ViT 32개 블록에는 빠져 있음**을 확인했고, ViT 블록에 `torch.utils.checkpoint` 패치와 `requires_grad` 안전장치를 적용해 **정확도 손실 0%로 Peak VRAM을 `23.53GB → 10.54GB` (-55.2%)** 로 낮추고 4개 핵심 구역 전부의 Gradient 전파(`grad_norm > 0`)를 검증했습니다.

---

## 1. 문제 배경: "LLM만 LoRA 붙인 건 VLM 파인튜닝이 반쪽짜리다"

농작물 병해충 진단 프로젝트(**MYSTIC**)에서 `YOLOv8` 탐지 결과와 작물 사진을 함께 입력받는 `Qwen2-VL` 파인튜닝을 진행하면서 중요한 아키텍처 피드백을 받았습니다.

기존 실험에서는 흔한 튜토리얼대로 LLM의 Attention 프로젝션 4개(`q_proj, k_proj, v_proj, o_proj`)에만 LoRA를 붙였고, 정작 이미지를 해석하는 **Vision Encoder(ViT)** 와 **Multimodal Projector(Merger)**, 그리고 지식을 저장하는 **LLM MLP**는 100% **Frozen** 상태였습니다.

이를 제대로 개선하기 위해 다음 2가지를 동시에 적용했습니다:
1. **Full Multimodal LoRA (326개 Linear 모듈 전량 해동)**
   - `Qwen2-VL-2B`: 학습 파라미터 `4.36M → 29.22M` (**6.7×**)
   - `Qwen2-VL-7B (4-bit QLoRA)`: 학습 파라미터 `10.09M → 51.16M` (**5.1×**)
   - *(함정 메모)* `target_modules="all-linear"`을 그대로 넘기면 `visual.patch_embed.proj`가 `nn.Linear`가 아닌 **`nn.Conv3d`** 이기 때문에 `peft 0.13.2`에서 `ValueError`가 발생합니다. 정규식(Regex)으로 정확한 `Linear` / `Linear4bit` 모듈 326개만 타겟팅해야 합니다.
2. **Dual-View 입력 (원본 전체 사진 + YOLO 확대 크롭 2장 동시 입력)**
   - 데이터셋 감사 결과 전체 해충의 `34.9%`가 `64px` 미만(최소 `11.8px`)의 초소형 개체였기 때문에, 전체 맥락용 원본 1장과 해충 부위 고해상도 확대 크롭 1장을 함께 입력했습니다.

그런데 이 설정으로 `Qwen2-VL-7B` 4-bit QLoRA 스모크 테스트를 돌리자마자 **Step 1에서 바로 CUDA OOM**이 터졌습니다.

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 260.00 MiB.
GPU 0 has a total capacity of 23.69 GiB of which 155.88 MiB is free.
Including non-PyTorch memory, this process has 23.52 GiB memory in use.
```

---

## 2. VLM(`Qwen2-VL`)의 3단 아키텍처 이해하기

원인을 파악하려면 먼저 VLM 내부가 어떤 모듈 파이프라인으로 구성되어 있는지 알아야 합니다.

```mermaid
flowchart LR
    IMG["Input Images (Dual-View: Raw + Crop)"] --> PE["patch_embed (Conv3d, Frozen)"]
    PE --> VIT["1. Vision Encoder (ViT: 32 Blocks - qkv, proj, fc1, fc2)"]
    VIT --> MERGER["2. Multimodal Merger (visual.merger.mlp.0 / mlp.2)"]
    TXT["Text Tokens (YOLO Hint + Prompt)"] --> EMB["embed_tokens"]
    MERGER --> DEC["3. LLM Decoder (28 Layers - Self-Attention + MLP)"]
    EMB --> DEC
    DEC --> LOSS["Cross-Entropy Loss & Backpropagation"]
```

1. **Vision Encoder (`ViT: Vision Transformer`, 32 blocks)**
   - 이미지를 `14×14` 픽셀 조각(**Patch**)으로 쪼개고, 32층의 Transformer 블록(`visual.blocks.0..31`)을 통과시켜 시각 특징 벡터(**Visual Embedding**)를 추출합니다.
2. **Multimodal Projector / Merger (`visual.merger`)**
   - ViT가 추출한 시각 벡터를 `2×2`로 병합·압축하고, LLM의 텍스트 임베딩 차원으로 사영(**Projection**)해 주는 브릿지 레이어입니다.
3. **LLM Decoder (`model.layers`, 28 layers)**
   - 시각 토큰과 텍스트 토큰을 함께 받아 다음 토큰을 자기회귀(**Autoregressive**) 방식으로 생성합니다. 각 레이어는 **Self-Attention**(`q/k/v/o_proj`)과 **MLP / FFN**(`gate/up/down_proj`)으로 구성됩니다.

---

## 3. CS 관점 원인 분석: 왜 7B 4-bit 모델이 23.5GB를 먹었는가?

### Forward Pass, Activation Memory, 그리고 Backpropagation
딥러닝 학습 1 Step은 두 단계로 구성됩니다:
- **Forward Pass**: 입력을 레이어 순서대로 통과시켜 예측값과 오차(**Loss**)를 계산.
- **Backward Pass (Backpropagation)**: 출력 Loss를 **Chain Rule(연쇄 법칙)** 로 출력층 → 입력층 방향으로 편미분해 각 파라미터의 기울기(**Gradient**)를 계산.

여기서 핵심은 **Activation Memory(활성화 메모리)** 입니다. Backward Pass에서 Chain Rule 미분을 하려면 Forward Pass 때 각 레이어에서 만들어진 **중간 출력 텐서(Activation)** 를 GPU **VRAM에 전부 캐싱**해 두어야 합니다.

### 기존 실험 vs 이번 실험의 메모리 차이
- **기존 실험 (OOM 없음)**: Vision Encoder(`visual.blocks`)가 **Frozen (`requires_grad=False`)** 상태였으므로, PyTorch의 **Autograd Engine**이 ViT 32층의 중간 Activation을 VRAM에 저장하지 않았습니다.
- **이번 실험 (OOM 발생)**:
  1. **ViT 32개 블록 전체가 Trainable (`requires_grad=True`)** 이 되면서 Autograd가 32층 ViT 내부의 Attention·MLP 중간 Activation을 전부 VRAM에 쌓기 시작했습니다.
  2. **Dual-View 2장 동시 입력**으로 ViT 입력 Patch 수가 ~2,100개로 늘어나면서, **ViT 32층의 Activation만으로 약 16GB**를 점유해 RTX 3090(24GB)을 초과했습니다.

### 결정적 원인: `transformers 4.46.3` 소스 코드의 빈틈
`prepare_model_for_kbit_training(..., use_gradient_checkpointing=True)`를 분명히 켰는데도 왜 ViT Activation이 그대로 쌓였을까요?  
`transformers 4.46.3`의 `modeling_qwen2_vl.py` 내부 코드를 확인해 보니 답이 바로 나왔습니다:

- **LLM Decoder (`Qwen2VLModel.forward`)**: `if self.gradient_checkpointing and self.training:` 분기에서 `self._gradient_checkpointing_func(...)` 호출이 구현되어 있음.
- **Vision Encoder (`Qwen2VisionTransformerPretrainedModel.forward`)**:
  ```python
  # transformers 4.46.3 실제 구현 — Gradient Checkpointing 분기가 아예 없음!
  for blk in self.blocks:
      hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
  ```

즉, **LLM Decoder(28층)에는 메모리 절약이 켜져 있었지만, 정작 가장 큰 텐서를 다루는 ViT(32층)에는 Gradient Checkpointing이 빠져 있었던 것**입니다.

---

## 4. 해결책: `Gradient Checkpointing` (= `Activation Checkpointing`)

컴퓨터공학에서 가장 자주 등장하는 **Time–Space Trade-off (연산 시간 vs 메모리 교환)** 기법입니다.

| 방식 | Forward 시 VRAM 저장 | Backward 시 동작 | Activation 메모리 복잡도 | 수학적 Gradient 결과 |
| :--- | :--- | :--- | :---: | :---: |
| **기본 Autograd** | 32개 블록 내부의 모든 중간 Activation 저장 | 저장된 텐서로 즉시 미분 | `O(L)` | 동일 |
| **Gradient Checkpointing** | 각 블록의 **입구 텐서(Checkpoint)만 저장**, 내부는 폐기 | 필요한 시점에 해당 블록만 Forward **재계산(Recomputation)** 후 미분 | `O(1)` (블록 1개 수준) | **100% 동일 (손실 0%)** |

Forward 연산을 한 번 더 수행하므로 학습 시간만 약 20~30% 증가하지만, **모델의 정확도·수렴 결과는 수학적으로 100% 동일**하면서 VRAM을 획기적으로 절약합니다.

### 실제 적용 패치 코드 (`enable_vision_grad_checkpointing`)

```python
import types
import torch
from torch.utils.checkpoint import checkpoint


def enable_vision_grad_checkpointing(visual):
    """Patch Qwen2-VL's 32 ViT blocks with activation checkpointing (missing in transformers 4.46.3)."""
    def _ckpt_forward(self, hidden_states, grid_thw):
        hidden_states = self.patch_embed(hidden_states)
        # [중요] patch_embed(Conv3d)는 Frozen이라 출력의 requires_grad가 False일 수 있음.
        # 이를 True로 명시하지 않으면 checkpoint 내부 블록의 Autograd 그래프가 끊길 수 있음!
        if self.training and not hidden_states.requires_grad:
            hidden_states = hidden_states.detach().requires_grad_(True)

        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(dim=0, dtype=torch.int32)
        cu_seqlens = torch.nn.functional.pad(cu_seqlens, (1, 0), value=0)

        for blk in self.blocks:
            if self.training:
                hidden_states = checkpoint(
                    blk, hidden_states, cu_seqlens, rotary_pos_emb, use_reentrant=False
                )
            else:
                hidden_states = blk(
                    hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb
                )
        return self.merger(hidden_states)

    visual.forward = types.MethodType(_ckpt_forward, visual)
```

> **실무 디테일 2가지**
> 1. `if self.training:` 분기 덕분에 **추론(`model.eval()`) 시에는 재계산 오버헤드가 0%** 입니다.
> 2. `visual.patch_embed`는 첫 단의 Frozen `Conv3d` 레이어라 그 출력이 `requires_grad=False`로 나옵니다. `hidden_states.requires_grad_(True)`를 명시해 주지 않으면 PyTorch `checkpoint`가 하위 ViT 블록의 Gradient 계산을 건너뛰는 **Silent Freeze 버그**가 발생할 수 있습니다.

---

## 5. 실측 검증 결과: VRAM -55.2% 절감 + 4개 구역 Gradient Flow Audit

패치 적용 직후 단일 `RTX 3090 (24GB)`에서 **최악 시퀀스 길이(Dual-View 2장 + Turn-2 멀티턴, `seq_len=894`)** 로 1-step Forward + Backward를 실측했습니다.

### Peak VRAM 비교 (RTX 3090 24GB)

| 모델 & 조건 | 패치 전 (No ViT Checkpointing) | 패치 후 (With ViT Checkpointing) | 절감량 |
| :--- | :---: | :---: | :---: |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-1, `seq=844`)** | `23.53 GB` (**OOM Crash**) | **`10.40 GB`** | **-13.13 GB (-55.8%)** |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-2, `seq=894`)** | OOM (실행 불가) | **`10.54 GB`** (여유 13.1GB) | **안정 실행** |
| **Qwen2-VL-2B (BF16, Dual-View Turn-2, `seq=894`)** | — | **`14.97 GB`** (여유 8.7GB) | **안정 실행** |

### 4개 구역 Gradient Flow Audit (`grad_norm > 0` 자동 검증)

QLoRA + Gradient Checkpointing 조합에서는 런타임 에러 없이 학습이 돌아가는데도 **특정 구역의 Gradient가 조용히 `0.0`이 되는 실수**가 흔합니다. 따라서 본 학습 진입 전, 4개 핵심 컴포넌트의 Gradient L2 Norm이 모두 `> 0`인지 `assert`로 검증했습니다.

| 모듈 구역 (Bucket) | 역할 | 7B Trainable Params | 7B `grad_norm` (Turn-2) | 2B `grad_norm` (Turn-2) | 상태 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`vision_blocks`** | ViT 32층 (`qkv, proj, fc1, fc2`) | `10,485,760` | `0.3301` | `3.2463` | **PASS (`> 0`)** |
| **`visual_merger`** | Multimodal Projector (`mlp.0, 2`) | `303,104` | `0.2248` | `0.1643` | **PASS (`> 0`)** |
| **`llm_attn`** | LLM Self-Attention (`q/k/v/o_proj`) | `10,092,544` | `4.8055` | `8.1713` | **PASS (`> 0`)** |
| **`llm_mlp`** | LLM FFN (`gate/up/down_proj`) | `30,277,632` | `5.4636` | `7.9530` | **PASS (`> 0`)** |

---

## 6. CS 전공생용 핵심 영문 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 (CS / DL 정의) |
| :--- | :--- |
| **ViT (Vision Transformer)** | 이미지를 `14×14` Patch 시퀀스로 분할해 Transformer 블록으로 처리하는 시각 인코더 |
| **Multimodal Projector / Merger** | ViT의 시각 벡터 차원을 LLM의 텍스트 임베딩 공간으로 정렬·사영하는 브릿지 레이어 |
| **Forward / Backward Pass** | 순전파(예측 및 Loss 계산) / 역전파(Chain Rule로 각 파라미터의 Gradient 계산) |
| **Activation Memory** | Backward 미분 계산을 위해 Forward 시 VRAM에 임시 캐싱되는 레이어별 중간 출력 텐서 |
| **OOM (Out Of Memory)** | `Weights + Optimizer States + Gradients + Activations` 합계가 GPU VRAM을 초과해 프로세스가 종료되는 오류 |
| **Gradient Checkpointing** | 중간 Activation을 버리고 Backward 시 재계산하여 메모리를 `O(L) -> O(1)`로 줄이는 Time–Space Trade-off 기법 |
| **Autograd & `requires_grad`** | PyTorch의 자동 미분 엔진과 특정 텐서를 Computational Graph에 포함할지 결정하는 플래그 |
| **Gradient Flow (`grad_norm > 0`)** | 출력 Loss의 오차 신호가 역전파를 타고 목표 레이어 가중치까지 실제로 전달되는지 검증하는 지표 |

---

## Next Episode Preview

**[EP.02] Full Multimodal LoRA vs Pure LLM — 눈(ViT)과 연결층(Merger)까지 제대로 해동하면 VLM은 순수 LLM을 이길 수 있을까?**  
- 326개 전 모듈 해동 + Dual-View Crop + Modality Dropout(50/30/20) + 고신뢰도(89.7%) 오탐 스트레스 테스트 + 150장 Vision-Only 전수 교차검증 결과 공개 예정!

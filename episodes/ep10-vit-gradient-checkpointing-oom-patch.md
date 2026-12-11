# [EP.10] `transformers 4.46.3` 소스 패치 — ViT Gradient Checkpointing으로 VRAM 23.5GB → 10.5GB (-55.2%)

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep10-vit-gradient-checkpointing-oom-patch.md)** | 📚 [전체 목차](../README.md)

> **Period**: 15 ~ 16주차 (엔지니어링 트러블슈팅 딥다이브)  
> **TL;DR**  
> EP.09에서 설계한 **Full Multimodal QLoRA (326개 Linear 모듈 전량 해동)** 와 **Dual-View (원본 + 확대 크롭 2장)** 를 `Qwen2-VL-7B`에 적용하자, 단일 RTX 3090(24GB)에서 **`23.53GB`로 CUDA OOM**이 발생했습니다.  
> `transformers 4.46.3` 소스를 직접 추적한 결과 **LLM Decoder에만 Gradient Checkpointing이 적용되어 있고 ViT 32개 블록에는 빠져 있음**을 확인했고, ViT 블록에 `torch.utils.checkpoint` 패치와 `requires_grad` 안전장치를 적용해 **정확도 손실 0%로 Peak VRAM을 `23.53GB → 10.54GB` (-55.2%)** 로 낮추고 4개 핵심 구역 전부의 Gradient 전파(`grad_norm > 0`)를 검증했습니다.

---

## 1. 첫 번째 복병: PEFT `"all-linear"`의 `Conv3d` 함정

`Qwen2-VL`에서 Vision Encoder + Merger + LLM 전 Linear 레이어를 열기 위해 `LoraConfig(target_modules="all-linear")`을 넘기자마자 크래시가 발생했습니다:

```text
ValueError: Target module Conv3d(3, 1280, kernel_size=(2, 14, 14), stride=(2, 14, 14), bias=False) is not supported.
```

`Qwen2-VL`의 첫 입력층인 `visual.patch_embed.proj`가 `nn.Linear`가 아니라 **`nn.Conv3d`** 이고, `lm_head`도 제외해야 하기 때문입니다. `named_modules()` 전수 감사 후 정확한 **326개 Linear / Linear4bit 모듈만 매칭하는 정규식(Regex)** 으로 해결했습니다:
- **2B VLM**: 학습 파라미터 `4.36M → 29.22M` (**6.7×**)
- **7B VLM**: 학습 파라미터 `10.09M → 51.16M` (**5.1×**)

```python
VLM_ALL_LINEAR_REGEX = (
    r"^("
    r"visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])|"
    r"visual\.merger\.mlp\.[02]|"
    r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"
    r")$"
)
```

---

## 2. 두 번째 복병: 4-bit QLoRA인데 Step 1에서 `23.53GB` CUDA OOM!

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

### CS 관점 원인 분석: Activation Memory & `transformers 4.46.3`의 빈틈
딥러닝 학습의 **Backward Pass (Backpropagation)** 에서 Chain Rule 미분을 하려면, **Forward Pass** 때 각 레이어를 통과하며 만들어진 중간 출력 텐서(**Activation**)를 VRAM에 전부 캐싱해 두어야 합니다.
- 기존 실험에서는 `visual.blocks`가 **Frozen (`requires_grad=False`)** 이었기에 Autograd가 ViT 중간 Activation을 저장하지 않았습니다.
- 이번에 **ViT 32개 블록 전체가 Trainable (`requires_grad=True`)** 이 되면서, **Dual-View 2장(~2,100 Patches)** 의 32층 ViT 중간 Activation만으로 **~16GB VRAM**을 점유해 24GB GPU가 터진 것입니다.
- 실제 `transformers 4.46.3`의 `modeling_qwen2_vl.py` 소스를 까보니, **LLM Decoder(28층)** 에는 `self._gradient_checkpointing_func(...)`가 있었지만 **Vision Encoder(`Qwen2VisionTransformerPretrainedModel.forward`)** 에는 체크포인팅 코드가 아예 없었습니다:

```python
# transformers 4.46.3 실제 구현 — ViT 32개 블록에 Gradient Checkpointing 미구현!
for blk in self.blocks:
    hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb)
```

---

## 3. 해결책: `Gradient Checkpointing` (`Time–Space Trade-off: O(L) -> O(1)`)

**Gradient Checkpointing (Activation Checkpointing)** 은 전형적인 CS **Time–Space Trade-off** 기법입니다:
- Forward 시 블록 내부 중간 Activation을 모두 버리고 **입구 텐서(Checkpoint)만 저장** → Activation 메모리 복잡도 `O(L) -> O(1)`.
- Backward 시 필요한 블록만 **Forward를 한 번 재계산(Recomputation)** 하여 미분 → 학습 시간만 ~20~30% 증가, **수학적 Gradient 결과는 100% 동일 (정확도 손실 0%)**.

### 실제 패치 코드 (`enable_vision_grad_checkpointing`)

```python
import types
import torch
from torch.utils.checkpoint import checkpoint


def enable_vision_grad_checkpointing(visual):
    """Patch Qwen2-VL's 32 ViT blocks with activation checkpointing (missing in transformers 4.46.3)."""
    def _ckpt_forward(self, hidden_states, grid_thw):
        hidden_states = self.patch_embed(hidden_states)
        # [Autograd 안전장치] Frozen Conv3d(patch_embed) 출력은 requires_grad=False이므로
        # 명시적으로 True를 걸지 않으면 checkpoint 내부 ViT 블록의 Gradient가 0이 될 수 있음!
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

---

## 4. 실측 검증 결과: Peak VRAM `-55.2%` & 4개 구역 Gradient Flow Audit

### Peak VRAM 비교 (단일 NVIDIA RTX 3090 24GB)

| 모델 & 최악 시퀀스 조건 | 패치 전 | **패치 후 (ViT Checkpointing)** | 절감 효과 |
| :--- | :---: | :---: | :---: |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-1, `seq=844`)** | `23.53 GB` (**OOM**) | **`10.40 GB`** | **`-13.13 GB (-55.8%)`** |
| **Qwen2-VL-7B (4-bit QLoRA, Dual-View Turn-2, `seq=894`)** | OOM (실행 불가) | **`10.54 GB`** (여유 13.1GB) | **안정 실행** |
| **Qwen2-VL-2B (BF16, Dual-View Turn-2, `seq=894`)** | — | **`14.97 GB`** (여유 8.7GB) | **안정 실행** |

### 4개 구역 Gradient Flow Audit (`grad_norm > 0` 자동 `assert` 통과)

QLoRA + Checkpointing 조합에서 흔한 **Silent Freeze 버그(에러 없이 Gradient가 0이 되는 현상)** 를 원천 차단하기 위해 Step 1에서 4개 구역의 Gradient L2 Norm을 자동 검증했습니다:

| 모듈 구역 (Bucket) | 역할 | 7B Trainable Params | 7B `grad_norm` (Turn-2) | 2B `grad_norm` (Turn-2) | 상태 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`vision_blocks`** | ViT 32층 (`qkv, proj, fc1, fc2`) | `10,485,760` | `0.3301` | `3.2463` | **PASS (`> 0`)** |
| **`visual_merger`** | Multimodal Projector (`mlp.0, 2`) | `303,104` | `0.2248` | `0.1643` | **PASS (`> 0`)** |
| **`llm_attn`** | LLM Self-Attention (`q/k/v/o_proj`) | `10,092,544` | `4.8055` | `8.1713` | **PASS (`> 0`)** |
| **`llm_mlp`** | LLM FFN (`gate/up/down_proj`) | `30,277,632` | `5.4636` | `7.9530` | **PASS (`> 0`)** |

---

## 5. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **ViT (Vision Transformer)** | 이미지를 `14×14` Patch 시퀀스로 분할해 Transformer 블록으로 처리하는 시각 인코더 |
| **Activation Memory** | Backward 미분 계산을 위해 Forward 시 VRAM에 임시 캐싱되는 레이어별 중간 출력 텐서 |
| **Gradient Checkpointing** | 중간 Activation을 버리고 Backward 시 재계산하여 메모리를 `O(L) -> O(1)`로 줄이는 Time–Space Trade-off 기법 |
| **Autograd & `requires_grad`** | PyTorch의 자동 미분 엔진과 해당 텐서를 Computational Graph에 포함할지 결정하는 플래그 |
| **Silent Freeze / Gradient Flow Audit** | 런타임 에러 없이 특정 레이어 Gradient가 `0.0`이 되는 버그를 막기 위해 실제 `grad_norm > 0`을 실측 검증하는 절차 |

---

> **Prev**: [EP.09 — 실무 리뷰 반전 & 내 코드 4가지 결함 자체 감사](./ep09-ceo-critique-and-self-audit.md) | **Next**: *EP.11 — Full Multimodal LoRA VLM vs 동급 All-Linear Pure LLM 최종 성적표 (Coming Soon)*

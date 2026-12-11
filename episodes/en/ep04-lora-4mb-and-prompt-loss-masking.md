# [EP.04] The 4.2MB Miracle: PEFT LoRA Fine-Tuning & Prompt Loss Masking (`labels = -100`)

> 🇰🇷 **[한국어 버전](../ep04-lora-4mb-and-prompt-loss-masking.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 8 ~ Week 9  
> **TL;DR**  
> Instead of full fine-tuning all 2.2B parameters (`~4.4GB`), I froze the backbone and injected **PEFT LoRA** (`Rank 8`, **0.049% trainable params = 4.2MB**) paired with **`Prompt Loss Masking (labels = -100)`**. Within 2 epochs (~53 seconds), **refusal rate collapsed from `80% → 0%`** and **3-stage format adherence jumped from `0% → 100%`**.

---

## 1. Why PEFT LoRA Over Full Fine-Tuning?

Updating all 2.2B weights ($W_0 \in \mathbb{R}^{d \times k}$) on a compact dataset causes two immediate failures:
1. **VRAM Exhaustion**: Weights + gradients + AdamW optimizer moments easily blow past 24GB VRAM *(empirically verified via real OOM logs in EP.06)*.
2. **Catastrophic Forgetting**: Aggressive full-weight updates degrade general fluency and reasoning.

### How LoRA (Low-Rank Adaptation) Works
Freeze $W_0$ and factorize the weight update $\Delta W$ into two low-rank matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$):

$$h = W_0 x + \frac{\alpha}{r} (B A) x$$

- Initializing $A$ randomly and $B = 0$ ensures $\Delta W = BA = 0$ at step 0, preserving base-model stability at launch.
- At `Rank r=8` on `q_proj` and `v_proj`, only **~1.09M parameters (`0.049%`, `4.2MB` on disk)** are trained.

---

## 2. The Key Algorithmic Breakthrough: `Prompt Loss Masking (labels = -100)`

Computing standard causal cross-entropy loss across the *entire* sequence caused noisy convergence because the model wasted capacity memorizing input prompts and Stage-1 metadata.

```text
[System Prompt + Image Tokens + YOLO Hint + User Question]  -->  [Assistant 3-Stage Report]
 \___________________ labels = -100 (MASKED!) ___________/        \____ Loss Region ______/
```

Using PyTorch `CrossEntropyLoss`'s built-in `ignore_index = -100`, I masked all input prompt and visual tokens so 100% of gradient updates focused solely on generating the structured 3-stage answer:

```python
full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

inputs = processor(text=[full_text], images=[img], padding=True, return_tensors="pt").to(device)
prompt_inputs = processor(text=[prompt_text], images=[img], padding=True, return_tensors="pt").to(device)

labels = inputs.input_ids.clone()
labels[:, :prompt_inputs.input_ids.shape[1]] = -100  # Mask prompt + visual tokens completely
inputs["labels"] = labels
```

---

## 3. Baseline vs. LoRA + Prompt Loss Masking Results

| Metric | Zero-Shot Baseline | **LoRA (`r=8`) + Prompt Loss Masking** | Impact |
| :--- | :---: | :---: | :--- |
| **Trainable Params** | `0%` | **`0.049%` (`4.2MB` adapter)** | Ultra-lightweight plugin |
| **Training Time (2 Epochs)** | — | **~53 seconds** | Rapid convergence |
| **Refusal Rate** | `80.0%` | **`0.0%`** | **Completely eliminated** |
| **3-Stage Format Adherence** | `0.0%` | **`100.0%`** | **Locked schema compliance** |

Turning a 4.4GB foundation model into a domain specialist with a **4.2MB adapter** felt like magic—until the weekly research review dismantled my complacency with three surgical questions.

---

## 4. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **PEFT** | Parameter-Efficient Fine-Tuning — adapting foundation models by training <1% of weights |
| **LoRA** | Low-Rank Adaptation — learning parallel rank-$r$ factorized update matrices $BA$ alongside frozen weights |
| **Prompt Loss Masking (`-100`)** | Setting prompt token labels to `ignore_index=-100` so loss and backpropagation apply strictly to assistant outputs |
| **Catastrophic Forgetting** | Loss of pre-trained general capabilities caused by over-updating full model weights on narrow datasets |
| **Causal LM Objective** | Autoregressive next-token cross-entropy prediction conditioned on preceding tokens |

---

> **Prev**: [EP.03 — 2-Stage VLM & 80% Refusal](./ep03-hybrid-vlm-pipeline-and-refusal.md) | **Next**: [EP.05 — Zero-Leakage 8:1:1 Split, 2×2 Ablation & LoRA Rank Sweep](./ep05-zero-leakage-ablation-and-rank-sweep.md)

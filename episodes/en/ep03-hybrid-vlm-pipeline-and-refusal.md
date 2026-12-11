# [EP.03] Beyond Classification: 2-Stage Hybrid VLM Architecture & The 80% Zero-Shot Refusal Shock

> 🇰🇷 **[한국어 버전](../ep03-hybrid-vlm-pipeline-and-refusal.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 8  
> **TL;DR**  
> To move beyond bare class labels, our team engineered a **2-Stage Hybrid Multimodal Pipeline** pairing a fast **Stage-1 Object Detector (`YOLO`)** with a compact **Stage-2 Vision-Language Model (`Qwen2-VL-2B-Instruct`)**. Yet zero-shot baseline evaluation delivered a cold shower: **80% refusal rate, 0% structured format adherence, and wild out-of-domain hallucinations**—proving prompt engineering alone cannot solve specialized domain reasoning.

---

## 1. Designing the 2-Stage Hybrid Multimodal Pipeline

We split system responsibilities across three clean stages:

```mermaid
flowchart LR
    RAW["Field Crop Image"] --> S1["Stage 1: Object Detector (YOLO)<br/>Class, Confidence, Count, BBox"]
    S1 --> BRIDGE["Prompt & Visual Bridge<br/>Dynamic Template (Single / Cluster / Normal)"]
    RAW --> BRIDGE
    BRIDGE --> S2["Stage 2: Compact VLM (Qwen2-VL-2B)<br/>3-Stage Structured Report"]
    S2 --> S3["Stage 3: Automated Evaluation<br/>Rubric & Blind A/B Testing"]
```

- **Stage 1 (Object Detection)**: A dedicated detector localizes tiny pests with bounding boxes, confidence scores, and counts in milliseconds.
- **Stage 2 (Multimodal Reasoning — My Role)**: `Qwen2-VL-2B-Instruct` (~2.2B params) synthesizes the image and Stage-1 cues into a strict **3-Stage Structured Report**:
  1. `[Diagnosis]` — Identified pest species and infestation stage
  2. `[Damage Symptoms]` — Biological feeding/damage mechanism
  3. `[Recommended Control]` — Official NCPMS-grounded chemical & eco-friendly protocols

---

## 2. The Cold Shower: Zero-Shot Baseline Evaluation

With the end-to-end plumbing connected, I ran baseline zero-shot inference using carefully crafted prompts—and hit a brick wall:

| Metric (Zero-Shot `Qwen2-VL-2B-Instruct`) | Measured Result | Failure Mode |
| :--- | :---: | :--- |
| **Refusal Rate** | **80.0%** | *"I apologize, I cannot analyze this image to provide a diagnosis. Please consult a specialist."* |
| **3-Stage Format Adherence** | **0.0%** | Completely ignored required report sections |
| **Domain Hallucination** | **Severe** | On the 20% it answered, invented unrelated concepts outside agriculture |

### Root Cause
General-purpose 2B VLMs sit far **Out-of-Distribution (OOD)** on specialized Korean crop pests. Under high uncertainty, RLHF safety alignment defaults to polite refusal rather than domain-grounded diagnosis.

---

## 3. Building Ground Truth From Scratch

Since our raw archive contained zero descriptive text labels (EP.01), I curated a clean multimodal **Supervised Fine-Tuning (SFT)** dataset directly from official Korean Rural Development Administration (NCPMS) guidelines—enforcing identical 3-stage formatting across every target response.

> **Key Takeaway**: Prompt engineering unlocks knowledge a model *already has*; it cannot inject missing domain expertise or rigid production schemas. **Fine-tuning was non-negotiable.**

---

## 4. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **VLM (Vision-Language Model)** | Multimodal neural architecture jointly processing visual tokens and text tokens to generate natural language |
| **Zero-Shot Prompting** | Querying a pre-trained model on a new task purely via instructions without updating weights |
| **Hallucination** | Generating fluent but factually ungrounded or out-of-domain content |
| **Safety Refusal** | Conservative alignment behavior where an uncertain model declines to answer |
| **OOD (Out-of-Distribution)** | Inputs whose visual or semantic distribution diverges sharply from pre-training data |

---

> **Prev**: [EP.02 — In-Memory Streaming & ResNet-18](./ep02-inmemory-streaming-and-resnet18.md) | **Next**: [EP.04 — The 4.2MB Miracle: PEFT LoRA & Prompt Loss Masking](./ep04-lora-4mb-and-prompt-loss-masking.md)

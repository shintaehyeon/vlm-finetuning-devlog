# [EP.02] No Local Disk? In-Memory Remote Streaming Dataloader & ResNet-18 on Apple MPS

> 🇰🇷 **[한국어 버전](../ep02-inmemory-streaming-and-resnet18.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Week 6 ~ Week 7  
> **TL;DR**  
> Unable to copy 600GB of raw images onto a local SSD, I built a custom PyTorch **In-Memory Streaming `Dataset`** that pulls raw image bytes directly from remote storage into RAM buffers (`io.BytesIO`), decodes them into tensors on the fly, and frees them right after each mini-batch. With **0GB of local disk writes**, I trained a **ResNet-18 Transfer Learning** classifier on **Apple Metal MPS** to **100.00% validation accuracy** with sub-second live inference.

---

## 1. Engineering Constraint: 600GB Archive vs. Laptop Storage

Downloading and extracting hundreds of thousands of 3,300px images locally was a non-starter due to storage limits and Disk I/O bottlenecks. The workaround was pure systems engineering:

> **Zero Disk Writes.** Stream raw bytes over an encrypted channel into RAM (`io.BytesIO`), decode directly into PyTorch tensors, and release batch memory immediately after forward/backward passes.

```mermaid
flowchart LR
    NAS["Remote Storage / NAS (600GB+)"] -->|"SFTP Byte Stream"| BUF["RAM Buffer (io.BytesIO)"]
    BUF -->|"PIL Decode + Resize (224x224)"| TENSOR["PyTorch Tensor Batch"]
    TENSOR -->|"Apple Metal MPS / CUDA"| MODEL["ResNet-18 Transfer Learning"]
    MODEL -->|"Free Batch RAM"| GC["Zero Local Disk Footprint"]
```

---

## 2. Streaming Resilience & Live Terminal Telemetry

Overnight streaming runs initially stalled from dropped remote sockets and silent timeouts. To stabilize training, I added retry handling plus live terminal telemetry monitors (`monitor_server19_live.py`, `terminal_progress.py`) tracking GPU temperature, VRAM utilization, and epoch throughput in real time.

---

## 3. ResNet-18 Transfer Learning Benchmark (Apple Metal MPS)

Starting from ImageNet-pretrained **ResNet-18** weights and replacing the final linear head (`fc`) for 10 crop categories, training converged rapidly over 10 epochs:

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `0.1961` | `95.08%` | `0.0005` | `100.00%` | Rapid transfer convergence in Epoch 1 |
| **02** | `0.0049` | `99.92%` | `0.0007` | `100.00%` | Stabilizing |
| **03** | `0.0399` | `98.92%` | `0.5549` | `90.67%` | Brief LR spike oscillation |
| **06** | `0.0029` | `100.00%` | `0.0002` | `100.00%` | Re-stabilized |
| **10** | `0.0013` | `100.00%` | **`0.0001`** | **`100.00%`** | Saved checkpoint (`mac_resnet18_crop_disease.pth`) |

---

## 4. The Realization After "100% Accuracy": A Classifier Only Solves Half the Problem

Running `predict_disease.py` returned `Class + 99.9% confidence` in under a second—yet exposed two real-world limitations:
1. **Bare Labels Aren't Actionable**: Telling a farmer *"Class A (99.9%)"* without explaining symptoms, severity, or pesticide rotation protocols is only half an answer.
2. **No Spatial Localization**: Whole-image classification cannot pinpoint tiny insects or count multiple individuals on a leaf.

Starting in Week 8, we pivoted to a **2-Stage Hybrid Architecture**: **Stage 1 Object Detection (`YOLO`) + Stage 2 Vision-Language Reasoning (`Qwen2-VL`)**.

---

## 5. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **In-Memory Streaming (`io.BytesIO`)** | Decoding byte streams directly inside RAM buffers without writing intermediate files to disk |
| **Transfer Learning** | Initializing a neural network with weights pre-trained on a massive dataset (e.g., ImageNet) and adapting it to a new target task |
| **ResNet-18** | Classic lightweight CNN using residual skip connections to mitigate vanishing gradients |
| **Apple Metal MPS** | PyTorch GPU acceleration backend on Apple Silicon unified memory (`device="mps"`) |

---

> **Prev**: [EP.01 — 600GB Metadata Audit](./ep01-summer-rag-and-600gb-metadata.md) | **Next**: [EP.03 — 2-Stage Hybrid VLM & The 80% Refusal Shock](./ep03-hybrid-vlm-pipeline-and-refusal.md)

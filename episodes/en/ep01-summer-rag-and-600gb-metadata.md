# [EP.01] From Summer RAG Prototype to Auditing 600GB & 197,904 Metadata Records

> 🇰🇷 **[한국어 버전](../ep01-summer-rag-and-600gb-metadata.md)** | 🇺🇸 **English** | 📚 [Series Home](../../README_EN.md)

> **Timeline**: Summer Break ~ Week 6  
> **TL;DR**  
> What started during summer break as a text-only agricultural **RAG (Retrieval-Augmented Generation)** prototype quickly collided with a field reality: farmers rarely know the exact name of an unfamiliar pest or disease. Pivoting to vision-first multimodal AI led me to audit **600GB+ of raw datasets (197,904 JSON metadata records)**—learning early that *having hundreds of gigabytes of data* and *having data your model can actually train on* are two completely different worlds.

---

## 1. The Summer Starting Point: Why Text-Only RAG Wasn't Enough

During summer break, I built an early **RAG** prototype indexing agricultural pest-control manuals into a vector database. Given a pest name in text, it retrieved solid domain advice. Yet one practical question exposed the gap:

> **"If a farmer doesn't even know the name of the insect chewing their crop, how do they start a text query?"**

That realization drove our shift toward an end-to-end multimodal pipeline: **Field Photo (Computer Vision) → Pest/Disease Identification → Actionable Control Prescription (Language Generation)**, backed by massive public datasets (`AI Hub 073 Open-Field Crop Disease`, 600GB+ & `072 Open-Field Crop Pest`, 100k+ images).

---

## 2. Hitting the 600GB Wall: Map the Terrain Before Training

Opening the raw archive surfaced two immediate engineering constraints:
1. **Local Storage Ceiling**: At 600GB+ compressed, the dataset could not fit on a laptop SSD.
2. **Opaque Raw Metadata & Missing Text Labels**: Over 190,000 JSON files existed, yet class balance, lesion ratios, resolutions, and descriptive prescriptions were completely uncharted.

Before touching a single neural network layer, I wrote an automated metadata parser (`analyze_all_metadata.py`) to scan **all 197,904 JSON files** and construct a structured dataset taxonomy.

---

## 3. Full Audit Results Across 197,904 Metadata Records

```mermaid
graph TD
    Root["Dataset Audit (197,904 JSON Records / 600GB+)"]
    Root --> Crop["1. Crop Distribution (10 Crops)"]
    Root --> Balance["2. Class Balance (Normal vs Disease)"]
    Root --> Risk["3. Severity Level (0 ~ 3)"]
    Root --> Spatial["4. Spatial & Resolution Stats"]

    Balance --> B1["Normal: 102,473 (51.78%)"]
    Balance --> B2["Disease: 95,431 (48.22%)"]

    Risk --> R0["Lv.0 Normal: 51.79%"]
    Risk --> R1["Lv.1 Mild: 19.25%"]
    Risk --> R2["Lv.2 Moderate: 15.30%"]
    Risk --> R3["Lv.3 Severe: 13.67%"]

    Spatial --> S1["Mean Resolution: 3,383 x 3,342 px"]
    Spatial --> S2["Mean Lesion BBox Area Ratio: 45.02%"]
```

### 4 Key Takeaways From the Audit
1. **Near-Ideal Binary Balance**: Normal (`102,473`, `51.78%`) vs. Disease (`95,431`, `48.22%`).
2. **Crop-Level Imbalance**: Cabbage (`18.23%`), Pepper (`16.66%`), and Napa Cabbage (`14.90%`) dominated, while Soybean (`4.95%`) and Tomato (`7.61%`) were underrepresented—requiring careful **Class Imbalance** handling.
3. **Ultra-High Resolution Bottleneck**: Average image size was `3,382.9 × 3,342.4 px`, creating severe disk/network I/O overhead during resizing.
4. **Zero Characters of Descriptive Ground Truth**: While bounding-box coordinates were plentiful, the raw dataset contained **zero text explanations or treatment protocols** needed to fine-tune a downstream Vision-Language Model.

---

## 4. CS / ML Core Terminology Cheat Sheet

| Term | Concise CS / ML Definition |
| :--- | :--- |
| **RAG (Retrieval-Augmented Generation)** | Retrieving relevant external documents and injecting them into an LLM prompt to ground generation and reduce hallucinations |
| **EDA (Exploratory Data Analysis)** | Auditing raw distributions, missing values, class skew, and image resolutions before writing model code |
| **Class Imbalance** | Uneven class frequencies that bias models toward majority classes unless mitigated |
| **Bounding Box (BBox)** | Rectangular spatial annotation `(x, y, w, h)` localizing a target object inside an image |

---

> **Next**: [EP.02 — No Local Disk? In-Memory Remote Streaming Dataloader & ResNet-18 on Apple MPS](./ep02-inmemory-streaming-and-resnet18.md)

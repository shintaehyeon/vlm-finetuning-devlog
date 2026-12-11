# [EP.02] 디스크가 없으면 RAM으로 — 인메모리 스트리밍 데이터로더와 ResNet-18 Apple MPS 학습

> 🇰🇷 **한국어** | 🇺🇸 **[English Version](./en/ep02-inmemory-streaming-and-resnet18.md)** | 📚 [전체 목차](../README.md)

> **Period**: 6 ~ 7주차  
> **TL;DR**  
> 600GB 원천 이미지를 로컬 디스크에 내려받을 수 없는 환경에서, 원격 스토리지로부터 이미지 바이트를 **RAM 버퍼(`io.BytesIO`)로 직접 스트리밍해 텐서로 디코딩하고 배치 직후 휘발시키는 PyTorch 커스텀 `Dataset`** 을 구현했습니다. 이를 통해 로컬 디스크 저장 0GB로 **ResNet-18 Transfer Learning (Apple Metal MPS)** 을 완주해 10종 작물 분류 검증 정확도 **100.00%** 와 실시간 추론 데모를 확보했습니다.

---

## 1. 엔지니어링 제약: 600GB 데이터 vs 노트북 디스크 한계

수십만 장의 3,300px급 이미지를 매번 다운로드하고 압축을 푸는 것은 스토리지 용량과 Disk I/O 병목 측면에서 불가능했습니다. 해결 전략은 단순하지만 강력했습니다:

> **"디스크에 쓰지 말자(Zero Disk Write). 원격에서 바이트 스트림으로 읽어 RAM 위에서 바로 텐서로 변환하고, 미니배치 학습이 끝나면 즉시 메모리에서 해제하자."**

```mermaid
flowchart LR
    NAS["Remote Storage / NAS (600GB+)"] -->|"SFTP Byte Stream"| BUF["RAM Buffer (io.BytesIO)"]
    BUF -->|"PIL Decode + Resize (224x224)"| TENSOR["PyTorch Tensor Batch"]
    TENSOR -->|"Apple Metal MPS / CUDA"| MODEL["ResNet-18 Transfer Learning"]
    MODEL -->|"Free Batch RAM"| GC["Zero Local Disk Footprint"]
```

---

## 2. 구현 핵심: In-Memory Streaming `Dataset` & 실시간 모니터링 데몬

PyTorch의 `torch.utils.data.Dataset`에서 `__getitem__`이 로컬 파일 경로 대신 **원격 바이트 스트림 → `io.BytesIO` → `PIL.Image.open` → `torchvision.transforms`** 로 즉시 변환되도록 구현했습니다.

- **발생했던 실전 이슈**: 장시간 스트리밍 중 네트워크 타임아웃이나 세션 끊김으로 새벽 학습이 조용히 멈추는 현상 발생.
- **해결**: 예외 재시도 로직과 함께 백그라운드에서 GPU 온도·VRAM 점유율·Epoch 진행률을 실시간 출력하는 **터미널 모니터링 스크립트(`monitor_server19_live.py`, `terminal_progress.py`)** 를 별도로 구축했습니다.

---

## 3. ResNet-18 Transfer Learning 실측 결과 (Apple Metal MPS)

ImageNet으로 사전학습된 **ResNet-18**의 백본 특징 추출기를 활용하고 최종 분류 헤드(`fc`)를 10종 농작물 클래스로 교체하는 **전이학습(Transfer Learning)** 을 10 Epochs 수행했습니다.

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | 비고 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `0.1961` | `95.08%` | `0.0005` | `100.00%` | Pretrained Feature 덕분에 1 Epoch 만에 급속 수렴 |
| **02** | `0.0049` | `99.92%` | `0.0007` | `100.00%` | 안정화 |
| **03** | `0.0399` | `98.92%` | `0.5549` | `90.67%` | Learning Rate 스파이크로 일시 진동 |
| **06** | `0.0029` | `100.00%` | `0.0002` | `100.00%` | 재안정화 |
| **10** | `0.0013` | `100.00%` | **`0.0001`** | **`100.00%`** | 최종 가중치 저장 (`mac_resnet18_crop_disease.pth`) |

---

## 4. 성공 뒤에 마주한 진짜 질문: "단순 분류기는 현장 문제를 절반만 푼다"

`predict_disease.py`를 띄워 사진 한 장을 넣자 1초 미만으로 `Class + Confidence 99.9%`가 출력되었습니다. 하지만 곧바로 근본적인 제품·연구 한계에 직면했습니다:

1. **단일 라벨의 한계**: "고추 질병 (99.9%)"이라는 단어 하나만 던져주면 사용자는 **정확히 어떤 피해 증상인지, 지금 당장 어떤 방제 조치를 해야 하는지** 알 수 없습니다.
2. **위치 정보 부재**: 전체 이미지 분류(Image Classification)는 사진 속 작은 해충이 **어디에 몇 마리 있는지** 잡지 못합니다.

이 한계를 넘기 위해 8주차부터 **1단계 객체 탐지(`YOLO`) + 2단계 멀티모달 언어 모델(`Qwen2-VL`)** 의 2-Stage 하이브리드 아키텍처로 전환하게 됩니다.

---

## 5. CS / ML 핵심 용어 치트시트

| 영어 원문 (Term) | 핵심 개념 |
| :--- | :--- |
| **In-Memory Streaming (`io.BytesIO`)** | 데이터를 디스크 파일로 저장하지 않고 RAM 메모리 버퍼 위에서 바이트 스트림으로 직접 디코딩·소비하는 I/O 패턴 |
| **Transfer Learning (전이학습)** | 대규모 데이터(ImageNet 등)로 이미 학습된 가중치를 초기값으로 삼아 새 태스크에 소량 데이터로 빠르게 적응시키는 기법 |
| **ResNet-18 (Residual Network)** | Skip Connection(잔차 연결)으로 깊은 CNN의 기울기 소실(Vanishing Gradient)을 해결한 대표 경량 비전 백본 |
| **Apple Metal MPS** | Apple Silicon Mac의 통합 GPU에서 PyTorch 텐서 연산을 가속하는 백엔드 (`device="mps"`) |

---

> **Prev**: [EP.01 — 600GB 메타데이터 전수 분석](./ep01-summer-rag-and-600gb-metadata.md) | **Next**: [EP.03 — 2-Stage 하이브리드 VLM 설계와 기본 모델 80% 답변 거부 충격](./ep03-hybrid-vlm-pipeline-and-refusal.md)

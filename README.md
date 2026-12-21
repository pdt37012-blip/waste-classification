# EcoSort AI — Phân loại Rác thải Tái chế bằng ResNet-18, Attention & Grad-CAM

Đồ án học phần **Thị giác máy tính (MAT3562)** — Nhóm 38, Trường Đại học Khoa học Tự nhiên, ĐHQGHN (VNU-HUS).

Hệ thống phân loại ảnh rác thải thành 6 nhóm vật liệu: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`; tích hợp ba cơ chế Attention (**SMM**, **CBAM**, **ECA-Net**) với khởi tạo Identity ($2\sigma(0)=1{,}0$), trực quan hóa vùng chú ý **Grad-CAM**, thực nghiệm kiểm chứng đặc thù miền ảnh rác (`H1`–`H7`, `confusing_waste_v1`, *Temperature Scaling*) và ứng dụng web thời gian thực **EcoSort AI** (`src/app.py`).

- **Báo cáo PDF:** [report/Bao_cao_Nhom38_MAT3562.pdf](report/Bao_cao_Nhom38_MAT3562.pdf)
- **Ghi chú cuối:** [report/Ghi_chu_Nhom38_MAT3562_BW.docx](report/Ghi_chu_Nhom38_MAT3562_BW.docx)
- **Slide thuyết trình:** [slides/slides.pdf](slides/slides.pdf)
- **Ghi chú dữ liệu:** [report/data_preparation_report.md](report/data_preparation_report.md) · [src/data/README.md](src/data/README.md)

---

## 1. Cấu trúc thư mục

```text
waste-classification/
├── data/
│   ├── splits/                         # Danh sách chia train/val/test tất định (seed=2826)
│   ├── raw/                            # Dữ liệu gốc (không commit lên Git)
│   ├── external_sources/               # Nguồn tải ngoài như Imagenette-6 (không commit)
│   └── eval_sets/                      # Bộ confusing_waste_v1 sinh tự động (không commit)
├── models/                             # Checkpoint .pt cục bộ (không commit lên Git)
├── notebooks/                          # Notebook huấn luyện trên Kaggle/Colab
├── report/
│   ├── Bao_cao_Nhom38_MAT3562.pdf      # Báo cáo PDF cuối cùng
│   ├── main.tex                        # Mã nguồn LaTeX báo cáo chính
│   ├── Ghi_chu_Nhom38_MAT3562_BW.docx  # Ghi chú giải trình bản cuối (Nhóm 38)
│   ├── scripts/                        # Script thống kê Stage 2 & sinh biểu đồ báo cáo
│   └── dataset_metadata/               # Manifest & báo cáo nguồn bộ dữ liệu
├── results/
│   ├── results_summary.md              # Bảng tổng hợp độ chính xác chuẩn hóa
│   └── domain_experiments/             # Kết quả JSON/CSV các thí nghiệm H1–H7 & calibration
├── slides/                             # Mã nguồn LaTeX (slides.tex) và slide PDF
├── src/
│   ├── config.yml                      # Cấu hình tập trung (stage, seed, siêu tham số)
│   ├── app.py                          # Ứng dụng web một tệp EcoSort AI (HTTP/HTTPS/Streamlit)
│   ├── data/                           # Script xây dựng V3 & DataLoader/augmentation
│   ├── models/resnet18.py              # ResNet-18, AttentionBasicBlock, SMM, CBAM, ECA
│   ├── training/                       # Vòng lặp train, warm-up 5 ep, ReduceLROnPlateau, EarlyStop
│   ├── evaluation/                     # Độ đo phân loại, evaluate.py, run_analysis.py
│   ├── explainability/gradcam.py       # Grad-CAM gắn hook tại layer4[-1]
│   ├── experiments/                    # Thí nghiệm đối chứng miền rác vs tổng quát & calibration
│   └── test/                           # Kiểm thử tự động (pytest & smoke test)
├── requirements.txt
└── README.md
```

---

## 2. Cài đặt môi trường

Yêu cầu **Python ≥ 3.10**. Chạy từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu sử dụng GPU NVIDIA, hãy cài `torch` và `torchvision` tương ứng với phiên bản CUDA theo hướng dẫn của [PyTorch](https://pytorch.org/get-started/locally/), sau đó cài các thư viện còn lại trong `requirements.txt`.

---

## 3. Chuẩn bị dữ liệu

Đặt dữ liệu vào đúng cấu trúc 6 thư mục lớp bên trong `data/raw/`:

```text
data/raw/
├── trashnet/                           # Stage 1 — 2.527 ảnh
│   ├── cardboard/  glass/  metal/  paper/  plastic/  trash/
└── waste_merged_paper_trash_v3/        # Stage 2 — 22.750 ảnh
    ├── cardboard/  glass/  metal/  paper/  plastic/  trash/
```

| Giai đoạn | Bộ dữ liệu | Tổng ảnh | Tỷ lệ chia (`seed=2826`) | Nguồn tải |
|---|---|---:|---|---|
| Stage 1 | TrashNet | 2.527 | 70% Train / 30% Val | [Hugging Face](https://huggingface.co/datasets/garythung/trashnet) |
| Stage 2 | `waste_merged_paper_trash_v3` | 22.750 | 70% Train / 15% Val / 15% Test | [Kaggle](https://www.kaggle.com/datasets/pthghocdata/waste-merged-paper-trash-v3) |

Tải nhanh Stage 1 bằng Hugging Face CLI:

```powershell
python -m pip install huggingface_hub
hf download garythung/trashnet dataset-resized.zip --repo-type dataset --local-dir data/external_sources/trashnet
python -m zipfile -e data/external_sources/trashnet/dataset-resized.zip data/raw/trashnet
```

> **Lưu ý giấy phép:** Stage 2 (`waste_merged_paper_trash_v3`) tổng hợp từ nhiều nguồn công khai; một số ảnh từ NexTech14 áp dụng giấy phép `CC BY-NC 4.0`. Xem chi tiết tại [report/data_preparation_report.md](report/data_preparation_report.md).

---

## 4. Cấu hình, huấn luyện và đánh giá

Tệp cấu hình tập trung là [src/config.yml](src/config.yml) (hỗ trợ 5 kiến trúc: `resnet18_scratch`, `resnet18_fine_tune`, `resnet18_smm`, `resnet18_eca`, `resnet18_cbam`).

```powershell
# 1. Chạy kiểm thử tự động & kiểm tra forward pass
python -m pytest src/test/test_attention_checkpoint_layers.py src/test/test_app_checkpoint_selection.py -v
python -m src.test.test

# 2. Huấn luyện (mặc định đọc dataset.stage và model.name trong src/config.yml)
python -m src.training.train --stage 1
python -m src.training.train --stage 2

# 3. Đánh giá checkpoint trên tập Test / Validation
python -m src.evaluation.evaluate `
  --data-dir data/raw/waste_merged_paper_trash_v3 `
  --checkpoint "models\<run-folder>\resnet18_cbam_best_model.pt"

# 4. Sinh confusion matrix và bản đồ nhiệt Grad-CAM
python -m src.evaluation.run_analysis
```

Mỗi lượt huấn luyện chuẩn hóa dùng đầu vào `256×256`, SGD (`momentum=0.9`, `weight_decay=1e-4`), pha làm ấm **5 epoch đầu** cho `fc` + khối Attention (trừ `Scratch`), khởi tạo Identity (`2*sigmoid(0) = 1.0`), `ft_lr = 0.01`, `ReduceLROnPlateau(factor=0.1, patience=15)` và `EarlyStop(patience=40)`.

*(Mặc định nhẹ trong `src/config.yml` để `image_size: 128`, `batch_size: 190` cho phép chạy thử nhanh; khi tái tạo kết quả báo cáo chính thức, chỉnh `image_size: 256`, `batch_size: 95`.)*

---

## 5. Tổng hợp kết quả chuẩn hóa

| Giai đoạn | Mô hình (Layer) | Val Acc | Test Acc | Test/Val Macro-F1 |
|---|---|---:|---:|---:|
| Stage 1 | `ResNet-18 Scratch` | 87,48% | — | 0,8603 (Val) |
| Stage 1 | `ResNet-18 Fine-tune (ft_lr=1e-4)` | 88,54% | — | 0,8653 (Val) |
| Stage 1 | `ResNet-18 Fine-tune (ft_lr=0,01)` | 93,68% | — | 0,9262 (Val) |
| Stage 1 | `ResNet-18 + ECA (Layer 4)` | 92,36% | — | 0,9075 (Val) |
| Stage 1 | `ResNet-18 + CBAM (Layer 3)` | 93,54% | — | 0,9233 (Val) |
| Stage 1 | `ResNet-18 + CBAM (Layer 4)` | 93,94% | — | **0,9364** (Val) |
| Stage 1 | `ResNet-18 + SMM (Layer 4)` | 93,28% | — | 0,9203 (Val) |
| Stage 1 | `ResNet-18 + SMM (Layer 3)` | **94,07%** | — | 0,9287 (Val) |
| Stage 2 | `ResNet-18 + CBAM (Layer 4)` | **90,71%** | 89,66% | 0,8973 (Test) |
| Stage 2 | `ResNet-18 + SMM (Layer 4)` | 90,36% | 89,86% | 0,8988 (Test) |
| Stage 2 | `ResNet-18 + SMM (Layer 3)` | 90,27% | 90,16% | 0,9019 (Test) |
| Stage 2 | `ResNet-18 + CBAM (Layer 3)` | 89,89% | **90,21%** | **0,9026** (Test) |

Chi tiết toàn bộ run được ghi trong [results/results_summary.md](results/results_summary.md).

---

## 6. Chạy ứng dụng web EcoSort AI

Ứng dụng [src/app.py](src/app.py) chỉ nạp checkpoint cục bộ trong `models/`, **ưu tiên checkpoint Stage 2 mới nhất, nếu thiếu mới dùng Stage 1**, và tự suy luận tầng Attention (`layer3`/`layer4`) trực tiếp từ `state_dict`.

```powershell
# Chế độ HTTP (tự mở trình duyệt)
python src/app.py --port 8000 --open

# Chế độ HTTPS tự ký để mở camera trên điện thoại cùng mạng Wi-Fi
python src/app.py --host 0.0.0.0 --https --port 8443

# Chế độ Streamlit
python -m streamlit run src/app.py
```

Các điểm cuối REST API: `GET /api/health`, `GET /api/status?since=<N>`, `POST /api/predict` (trả xác suất 6 lớp, độ trễ ms và bản đồ nhiệt Grad-CAM Base64 PNG).

---

## 7. Thực nghiệm miền ảnh rác & biên dịch báo cáo

```powershell
# Phân tích đặc trưng vật lý ảnh (H7), đối chứng hai miền (H1–H6) và quét ft_lr
python -m src.experiments.eda_waste_vs_general
python -m src.experiments.run_paired_ablations
python -m src.experiments.run_ftlr_paired_check

# Sinh bộ kiểm thử confusing_waste_v1 và đánh giá Temperature Scaling
python -m src.experiments.build_confusing_dataset
python -m src.experiments.eval_confusing_and_calibration

# Biên dịch lại báo cáo PDF từ LaTeX
cd report
pdflatex -interaction=nonstopmode -jobname=Bao_cao_Nhom38_MAT3562 main.tex
pdflatex -interaction=nonstopmode -jobname=Bao_cao_Nhom38_MAT3562 main.tex
```

> Các kết quả có thể lệch nhẹ giữa phiên bản PyTorch, torchvision, CUDA/GPU và driver; `seed = 2826` đảm bảo tính tái lập của phép chia dữ liệu và giảm nhiễu ngẫu nhiên giữa các lần chạy.

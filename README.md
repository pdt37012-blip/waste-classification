# Waste Classification

Phân loại ảnh rác thành sáu lớp bằng ResNet-18: `cardboard`, `glass`, `metal`,
`paper`, `plastic` và `trash`. Dự án hỗ trợ hai giai đoạn dữ liệu; cấu hình,
split, checkpoint, đánh giá và ứng dụng dự đoán đều được quản lý trong repo.

## 1. Cài môi trường

Chạy các lệnh từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Yêu cầu Python 3.10 trở lên. Nếu cần GPU, cài PyTorch/torchvision phù hợp với
CUDA trên máy theo hướng dẫn chính thức của [PyTorch](https://pytorch.org/get-started/locally/),
rồi cài các dependency còn lại trong `requirements.txt`.

## 2. Chuẩn bị dữ liệu

Loader cần các thư mục lớp nằm trực tiếp bên trong thư mục dataset. Tên lớp
phải khớp chính xác với cấu hình:

```text
data/raw/
├── trashnet/
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
└── waste_merged_paper_trash_v3/
    ├── cardboard/
    ├── glass/
    ├── metal/
    ├── paper/
    ├── plastic/
    └── trash/
```

Ảnh có thể nằm trong thư mục con của lớp. Nếu file tải về có thêm một thư mục
bao ngoài, hãy đưa sáu thư mục lớp vào đúng đường dẫn ở trên. `source_url`
trong config chỉ ghi nguồn dữ liệu, không tự tải hoặc giải nén dataset.

### Stage 1 — TrashNet

- Thư mục: `data/raw/trashnet/`
- Nguồn tải: [TrashNet trên Hugging Face](https://huggingface.co/datasets/garythung/trashnet)
  (kho mã nguồn/tài liệu: [garythung/trashnet](https://github.com/garythung/trashnet)).
- Dataset gốc có 2.527 ảnh; phân bố hiện tại của repo: cardboard 403, glass 501,
  metal 410, paper 594, plastic 482, trash 137.

Có thể tải archive `dataset-resized.zip` từ Hugging Face CLI:

```powershell
python -m pip install huggingface_hub
hf download garythung/trashnet dataset-resized.zip --repo-type dataset --local-dir data/external_sources/trashnet
python -m zipfile -e data/external_sources/trashnet/dataset-resized.zip data/raw/trashnet
```

Sau khi giải nén, kiểm tra cấu trúc thư mục như sơ đồ ở trên.

### Stage 2 — Waste Merged Paper/Trash V3

- Thư mục: `data/raw/waste_merged_paper_trash_v3/`
- Nguồn tải: [waste-merged-paper-trash-v3 trên Kaggle](https://www.kaggle.com/datasets/pthghocdata/waste-merged-paper-trash-v3).
- Bản hiện tại có 22.750 ảnh: cardboard 3.678, glass 3.667, metal 3.712,
  paper 3.551, plastic 4.033, trash 4.109.

Tải archive từ trang Kaggle (cần đăng nhập nếu Kaggle yêu cầu), giải nén vào
`data/raw/waste_merged_paper_trash_v3/`, rồi kiểm tra đủ sáu thư mục lớp.

> **Giấy phép:** Trang Kaggle ghi MIT, nhưng V3 tổng hợp ảnh từ nhiều nguồn.
> Điều kiện của nguồn gốc vẫn có thể áp dụng cho từng ảnh; đặc biệt NexTech14
> có điều kiện CC BY-NC. Xem [báo cáo dữ liệu](report/data_preparation_report.md)
> và manifest trước khi phân phối lại.

Thông tin nguồn và pipeline xây dựng dataset được ghi thêm trong
[src/data/README.md](src/data/README.md).

## 3. Chọn stage và cấu hình

`src/config.yml` mặc định chọn stage 2 (`dataset.stage: 2`):

| Stage | `raw_data_dir` | Train | Validation | Test |
|---|---|---:|---:|---:|
| 1 | `data/raw/trashnet` | 0.70 | 0.30 | 0.00 |
| 2 | `data/raw/waste_merged_paper_trash_v3` | 0.70 | 0.15 | 0.15 |

Chọn stage trực tiếp khi chạy train bằng `--stage 1` hoặc `--stage 2`; nếu bỏ
tùy chọn, chương trình dùng `dataset.stage` trong config. Split được lưu ở `data/splits/`
và tự tạo lại khi stage, tỷ lệ, seed, thư mục dữ liệu hoặc số mẫu thay đổi.

Các thiết lập như `image_size`, `seed`, batch size, learning rate, optimizer và
model nằm trong `src/config.yml`. Model hiện có:

- `resnet18_scratch`
- `resnet18_fine_tune`
- `resnet18_smm`
- `resnet18_eca`
- `resnet18_cbam`

Đổi `model.name` trong config để chọn kiến trúc. Các model fine-tune/attention
dùng trọng số pretrained ImageNet và có thể cần Internet ở lần chạy đầu;
`resnet18_scratch` khởi tạo ngẫu nhiên. Model pretrained đóng băng backbone
trong 5 epoch warm-up đầu (cấu hình bằng `training.warmup_epochs`), sau đó
fine-tune toàn bộ mạng; lớp phân loại và attention vẫn được huấn luyện trong
giai đoạn warm-up.

## 4. Huấn luyện và kiểm tra

```powershell
# Huấn luyện theo cấu hình mặc định trong src/config.yml
python -m src.training.train

# Hoặc chỉ định một trong hai stage
python -m src.training.train --stage 1
python -m src.training.train --stage 2

# Kiểm tra cấu hình, DataLoader và một lượt forward
python -m src.test.test
```

Mặc định seed là `2826`. Mỗi lần train tạo một thư mục timestamp riêng:

- `models/<model>_<timestamp>/`: checkpoint best, best-loss và last.
- `results/<model>_<timestamp>/`: config của lần chạy, lịch sử epoch và summary.

## 5. Đánh giá

Đánh giá model đang chọn trong config trên dataset của stage đang hoạt động:

```powershell
python -m src.evaluation.evaluate
```

Mặc định script dùng checkpoint mới nhất của model đó. Có thể chỉ định checkpoint
hoặc dataset khác:

```powershell
python -m src.evaluation.evaluate `
  --data-dir data/raw/waste_merged_paper_trash_v3 `
  --checkpoint "models\<run-folder>\resnet18_smm_best_model.pt"
```

Thay `<run-folder>` bằng thư mục lần huấn luyện cần đánh giá.

Để tạo confusion matrix và Grad-CAM trên validation split:

```powershell
python -m src.evaluation.run_analysis
```

Kết quả đánh giá được lưu trong `results/`.

## 6. Chạy ứng dụng

App chỉ dùng checkpoint cục bộ trong `models/`; không tự tải model từ Drive.
Bốn run stage 2 mới nhất đã được kiểm tra trên split 70/15/15:

| Model | Layer | Run | Validation Acc | Test Acc |
|---|---:|---|---:|---:|
| `resnet18_smm` | 4 | `resnet18_finetune_smm_layer4_stage2_07122026_085631` | 90.36% | 89.86% |
| `resnet18_smm` | 4 | `resnet18_finetune_smm_layer4_stage2_07122026_044049` | 90.36% | 89.86% |
| `resnet18_cbam` | 3 | `resnet18_finetune_cbam_layer3_stage2_07122026_003556` | 89.89% | 90.21% |
| `resnet18_cbam` | 4 | `resnet18_finetune_cbam_layer4_stage2_06122026_140203` | 90.71% | 89.66% |

App mặc định ưu tiên run CBAM layer 4:
`models/resnet18_finetune_cbam_layer4_stage2_06122026_140203/resnet18_cbam_best_model.pt`.
Với checkpoint SMM, ECA và CBAM, app đọc vị trí attention (layer 3 hoặc layer 4)
từ state dict để khởi tạo đúng kiến trúc trước khi nạp trọng số.

Chạy từ thư mục gốc:

```powershell
python src\app.py --port 8000 --open
```

Để truy cập từ điện thoại cùng mạng, có thể bật HTTPS tự ký:

```powershell
python src\app.py --host 0.0.0.0 --https --port 8443
```

Hoặc chạy qua Streamlit:

```powershell
python -m streamlit run src\app.py
```

## Tái tạo kết quả

1. Cài cùng môi trường dependency và tải dataset vào đúng thư mục lớp.
2. Chọn `dataset.stage` và `model.name` trong `src/config.yml` (hoặc dùng `--stage`).
3. Chạy `python -m src.training.train`; cấu hình, seed, checkpoint và lịch sử
   được lưu theo từng lần chạy.
4. Chạy evaluation/analysis với stage và dataset tương ứng.

Các kết quả có thể lệch nhẹ giữa phiên bản PyTorch, torchvision, CUDA/GPU và
driver; seed cố định giúp tái tạo split và giảm khác biệt ngẫu nhiên, nhưng
không đảm bảo checkpoint giống từng byte trên mọi thiết bị.

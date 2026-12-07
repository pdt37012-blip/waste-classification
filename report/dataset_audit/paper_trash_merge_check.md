# Kết quả ghép paper và trash

Đã xuất dataset tại `data/raw/waste_merged_paper_trash_v3/`. Giữ các lớp ngoài `paper`/`trash` từ bộ cũ; hai lớp mục tiêu đã bỏ nhóm nhiễu đã thống nhất và được bổ sung từ RealWaste, phần ảnh Calheta, NexTech14 và CLICK.

| Lớp | Ảnh cuối | So với ngưỡng 3.500 |
|---|---:|---:|
| cardboard | 3.678 | +178 |
| glass | 3.667 | +167 |
| metal | 3.712 | +212 |
| paper | 3.551 | +51 |
| plastic | 4.033 | +533 |
| trash | 4.109 | +609 |
| **Tổng** | **22.750** | — |

## Phần bổ sung cho hai lớp mục tiêu

| Lớp | Bộ cũ sau lọc | RealWaste + Calheta | NexTech14 gốc | CLICK | Tổng |
|---|---:|---:|---:|---:|---:|
| paper | 2.565 | 504 | 105 | 377 crop | 3.551 |
| trash | 2.179 | 1.657 | 113 | 160 ảnh | 4.109 |

CLICK cung cấp crop từ annotation thủ công cho Crumbled Paper, Paper Cup và Paper Pack. Các cảnh có vật thể giấy không được đưa thêm lần nữa vào `trash`. 160 ảnh CLICK thêm cho `trash` được lấy từ cảnh có annotation rác và không có annotation giấy. NexTech14 chỉ giữ ảnh tên gốc, loại các biến thể `_aug`.

Khử gần trùng theo pHash 64-bit, khoảng cách Hamming ≤5, trong từng lớp mục tiêu trước khi ghi đầu ra. Manifest cuối có 22.750 dòng, không trùng đường dẫn hoặc SHA-256 ảnh đầu ra; mọi ảnh trong `paper` và `trash` mở được và có kích thước 256×256.

## License và ghi công

- [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste): CC BY 4.0.
- [Recyclable Waste Image Dataset — Mendeley](https://data.mendeley.com/datasets/h5pxbsdz4m/1): CC BY 4.0; chỉ dùng ảnh tại cơ sở Calheta trong phần bổ sung đã rà.
- [NexTech14 Waste Dataset — Mendeley](https://data.mendeley.com/datasets/p6hgv27jh4/1): CC BY-NC 4.0. Bản xuất có 218 ảnh từ nguồn này; điều kiện phi thương mại áp dụng cho các ảnh đó.
- [CLICK Trash Dataset — Mendeley](https://data.mendeley.com/datasets/htcvvz6fm2/1): trang bản ghi ghi CC BY 4.0. README đi kèm bản mirror ghi “license to be added”; giữ metadata license của bản ghi Mendeley và ghi rõ nguồn trong manifest.

Dataset là bộ đa license; không được coi toàn bộ ảnh là một license duy nhất. Xem `report/dataset_metadata/waste_merged_paper_trash_v3/manifest.csv`, `dataset_report.json` và README để biết nguồn/license từng ảnh và số lượng nguồn chính xác.

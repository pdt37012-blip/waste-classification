# Kết quả lọc nghiêm ngặt và ngưỡng 3.500 ảnh/lớp

> Snapshot lịch sử của bộ v2 trước khi thêm CLICK và NexTech14. Kết quả hiện tại đã hoàn tất trong [báo cáo tổng hợp](../data_preparation_report.md) và dataset `data/raw/waste_merged_paper_trash_v3/`.

## Dataset khuyến nghị

Đầu ra trung gian từng nằm tại `data/processed/waste_verified_context_v2/`; thư mục này đã bị xóa sau khi tạo dataset cuối. Bộ này chỉ dùng hai nguồn có license CC BY 4.0 và bằng chứng ngữ cảnh thải bỏ: RealWaste chụp tại bãi chôn lấp, và ảnh do tác giả thu tại cơ sở quản lý rác Calheta. Dữ liệu gốc không bị sửa.

| Lớp | Ảnh giữ lại | Còn thiếu tới 3.500 |
|---|---:|---:|
| cardboard | 587 | 2.913 |
| glass | 420 | 3.080 |
| metal | 804 | 2.696 |
| paper | 504 | 2.996 |
| plastic | 1.023 | 2.477 |
| trash | 1.660 | 1.840 |
| **Tổng** | **4.998** | — |

RealWaste cung cấp toàn bộ 4.752 ảnh landfill gốc cho 9 nhãn. Cardboard, Glass, Metal, Paper, Plastic được map thẳng; Miscellaneous Trash, Food Organics, Vegetation, Textile Trash được map vào trash và vẫn giữ nhãn phụ trong manifest. Các nhóm hữu cơ trong lớp trash là thức ăn thừa/lá cây được chụp ở bãi chôn lấp, không phải bữa ăn trên bàn. Từ nguồn Mendeley, bản cuối thêm 249 ảnh cơ sở xử lý rác sau khử trùng gần. Kết quả có 4.998 ảnh duy nhất; lớp nhỏ nhất 420.

## Vì sao chưa đạt 3.500 ảnh/lớp

Đã tìm và loại các nguồn bị trộn ảnh sản phẩm mới, bữa ăn, bát đĩa sạch, ảnh augmentation, hoặc thiếu giấy phép ảnh riêng. Bộ real_world ban đầu trông như ảnh ngoài đời nhưng bảng mẫu cho thấy vẫn có nhiều hộp, chai, cốc và đồ mới trên nền studio/bàn; vì vậy không dùng nó trong bản khuyến nghị. Nguồn CC BY 4.0 có ngữ cảnh thải bỏ xác thực chưa đủ ảnh cho mỗi lớp.

Không lấp số bằng nhân bản, augmentation, hay ảnh sạch. Muốn đạt 3.500 ảnh/lớp theo tiêu chí “đã bị thải bỏ”, cần thu thập thêm ảnh tại bãi/cơ sở xử lý cho từng lớp; nguồn hiện tại còn thiếu từ 1.840 đến 3.080 ảnh/lớp.

## Truy vết và dựng lại

- manifest.csv: nhãn, nguồn, nhãn gốc, context, license, đường dẫn nguồn và hash từng ảnh.
- filter_decisions.csv: quyết định giữ/loại cho ảnh từ hai nguồn đã khảo sát.
- dataset_report.json: số lượng và điều kiện lọc.
- [src/data/build_waste_verified_context_v2.py](../../src/data/build_waste_verified_context_v2.py): tải các ảnh RealWaste cần thiết qua mirror Hugging Face, khử trùng và tạo đầu ra.

Mọi ảnh theo CC BY 4.0; cần ghi công cả [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) và [Mendeley Recyclable Waste](https://data.mendeley.com/datasets/h5pxbsdz4m/1).

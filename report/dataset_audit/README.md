# Kiểm tra dataset rác

## Kết quả hiện tại

Bộ đang dùng là [`data/raw/waste_merged_paper_trash_v3/`](../../data/raw/waste_merged_paper_trash_v3/), 22.750 ảnh trên sáu lớp. `paper` có 3.551 ảnh và `trash` có 4.109 ảnh sau khi ghép bộ cũ với nguồn mới, bỏ các nhãn nhiễu đã thống nhất và lọc trùng.

Báo cáo từ đầu đến cuối nằm tại [`report/data_preparation_report.md`](../data_preparation_report.md). Mã pipeline nằm tại [`src/data/`](../../src/data/README.md).

## Tài liệu kiểm toán nguồn

- [`deep_source_search.md`](deep_source_search.md): tìm nguồn, license và quyết định dùng/loại.
- [`paper_trash_merge_check.md`](paper_trash_merge_check.md): số lượng sau khi ghép hai lớp mục tiêu.
- [`minimum_3500_feasibility.md`](minimum_3500_feasibility.md): đánh giá cũ trước khi thêm CLICK/NexTech14; chỉ giữ làm lịch sử.
- `review_all_images.csv`, `source_label_summary.csv` và các contact sheet: kiểm toán bộ cũ theo nhãn và mẫu ảnh.

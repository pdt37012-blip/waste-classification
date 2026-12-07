# Mã nguồn xử lý dữ liệu

Các script tạo, rà soát và nạp dataset được giữ tại đây. Báo cáo đầy đủ về dữ liệu, nguồn, license, lọc nhãn và kết quả: [`report/data_preparation_report.md`](../../report/data_preparation_report.md). Manifest của dataset gộp: [`report/dataset_metadata/waste_merged_paper_trash_v3/`](../../report/dataset_metadata/waste_merged_paper_trash_v3/).

## Pipeline

1. `prepare_trashnet6.py` dựng bộ nền curated từ TrashBusters và RealWaste.
2. `build_waste_context_filtered.py` là pipeline thử nghiệm, không dùng cho dataset cuối.
3. `build_waste_verified_context_v2.py` tải/lọc ảnh landfill và facility để tạo đầu vào v2.
4. `build_waste_merged_paper_trash_v3.py` ghép bộ nền curated, v2, NexTech14 và CLICK; metadata xuất riêng ngoài thư mục ảnh.
5. `dataset.py` là loader huấn luyện và ghi split theo đường dẫn trong `src/config.yml` (`data/splits/`).

Các bộ trung gian, archive nguồn và cache đã được xóa theo yêu cầu; chúng không có trong checkout hiện tại. Nếu dựng lại, cần tải lại các nguồn được ghi rõ URL/DOI, license và số ảnh trong báo cáo. Các script đặt đầu ra phát sinh dưới `data/processed/` và nguồn tải dưới `data/external_sources/`. `data/raw/trashnet/` là bản gốc 2.527 ảnh; `data/raw/real/` là bản lưu riêng của 33 ảnh tự thu thập đã được ghép vào bộ curated; dataset huấn luyện đang trỏ tới `data/raw/waste_merged_paper_trash_v3/`.

Dependency xử lý bổ sung nằm trong `requirements-data.txt`.

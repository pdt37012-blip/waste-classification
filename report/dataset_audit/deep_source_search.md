# Tìm sâu nguồn ảnh rác có giấy phép

Ngày kiểm tra: 2026-12-06. Mục tiêu là bổ sung ảnh thể hiện đồ bị thải bỏ, có giấy phép công khai và đủ nguồn gốc để truy vết. Không tính ảnh tăng cường, ảnh trùng hoặc ảnh tổng hợp là ảnh độc lập.

## Nguồn đã tải hoặc đã kiểm tra

| Nguồn | Giấy phép được công bố | Bằng chứng/ngữ cảnh | Quyết định |
|---|---|---|---|
| [RealWaste — UCI, DOI 10.24432/C5SS4G](https://archive.ics.uci.edu/dataset/908/realwaste) | CC BY 4.0 | 4.752 ảnh được chụp trong môi trường landfill; số lượng từng nhãn được công bố trên trang UCI. Có đủ chín nhãn và được giữ 4.749 ảnh sau khử gần/trùng. | Là nguồn chính cho bản cuối; map Cardboard/Glass/Metal/Paper/Plastic theo vật liệu; map Miscellaneous Trash, Food Organics, Vegetation và Textile Trash thành trash, vẫn lưu nhãn gốc. |
| [Recyclable Waste Image Dataset — Mendeley, DOI 10.17632/h5pxbsdz4m.1](https://data.mendeley.com/datasets/h5pxbsdz4m/1) | CC BY 4.0 | Trang ghi 1.000 ảnh do tác giả tự thu thập; archive tải về có 989 ảnh và README. Trong đó 250 ảnh thuộc Calheta Waste Management Facility: 126 cardboard, 15 metal, 4 paper, 105 plastic, không có glass. | Đã xem mẫu, giữ 249 ảnh duy nhất từ cơ sở sau khử trùng pHash; loại 740 ảnh đô thị/gia đình hoặc gần trùng. Manifest ghi nguồn và license cho từng ảnh được thêm. |
| [NexTech14 Waste Dataset — Mendeley, DOI 10.17632/p6hgv27jh4.1](https://data.mendeley.com/datasets/p6hgv27jh4/1) | CC BY-NC 4.0 | Bộ có nhiều biến thể `_aug...`; ảnh gốc `paper-N`/`trash-N` được chọn riêng. | Đã nhập 105 ảnh paper và 113 ảnh trash sau pHash dedup. Các biến thể augmentation bị loại; điều kiện phi thương mại áp dụng cho 218 ảnh. |
| [Merged Waste Classification Dataset — Mendeley, DOI 10.17632/x863v66fv3.1](https://data.mendeley.com/datasets/x863v66fv3/1) | CC BY 4.0 được trang ghi | 35.168 ảnh, được hợp nhất từ TrashNet, Garbage Classification, GD và RealWaste; các nguồn này trùng/đè lên nguồn hiện tại. | Không nhập như nguồn ảnh mới: nguy cơ trùng cao, không giải quyết lỗi ảnh sản phẩm và cần kiểm tra quyền của từng nguồn gốc trước khi tái sử dụng. |
| [CLICK Trash Dataset — Mendeley, DOI 10.17632/htcvvz6fm2.1](https://data.mendeley.com/datasets/htcvvz6fm2/1) | Trang Mendeley công bố CC BY 4.0; README trong bản mirror ghi license chưa được bổ sung | 1.126 ảnh litter ngoài trời, 2.213 polygon; các lớp Crumbled Paper, Paper Cup, Paper Pack định vị được giấy bị vứt bỏ. | Đã nhập 377 crop paper và 160 cảnh trash không có annotation giấy; ảnh được lọc trùng. Ghi chú khác biệt license trong README/manifest. |
| [Synthetic outdoor waste image dataset — Mendeley, DOI 10.17632/2x69gjbcz6.1](https://data.mendeley.com/datasets/2x69gjbcz6/1) | CC BY 4.0 được trang ghi | 6.000 ảnh tổng hợp bằng cách ghép vật thể waste lên nền đường phố/công viên. | Không dùng để tăng số ảnh rác thật; ảnh tổng hợp có thể hữu ích riêng cho augment nhưng không được tính là ảnh độc lập thật. |
| [TACO](https://github.com/pedropro/TACO) | Giấy phép phụ thuộc từng ảnh; annotation có CC BY 4.0 | Ảnh litter ngoài trời; chỉ khoảng 1,5 nghìn cảnh và nhiều lớp đối tượng không cân bằng. | Không gộp hàng loạt do license ảnh khác nhau và số lượng không đủ. |
| [ZeroWaste](https://github.com/dbash/zerowaste) | CC BY-NC 4.0 | Ảnh băng chuyền phân loại, hữu ích cho cardboard, soft/rigid plastic và metal; không có đủ glass, paper, trash. | Không gộp vào bộ tổng hợp vì giới hạn phi thương mại và thiếu lớp. |

## Nguồn loại khỏi danh sách dùng

- Garbage Classification V2 / mirror: mẫu ảnh có rau quả tươi, ly uống sạch và sản phẩm mới; tái tạo đúng lỗi người dùng nêu.
- TrashBox: nguồn ảnh lấy từ web nhưng không xác minh được license cho từng ảnh.
- Bộ gắn license tổng hợp nhưng không có provenance rõ: không nhập chỉ dựa vào nhãn CC trên bản tổng hợp.

## Kết luận về khả năng đạt 3.500 ảnh/lớp

Đánh giá ban đầu là snapshot trước khi thêm CLICK và NexTech14. Dataset hoàn thiện hiện nằm tại `data/raw/waste_merged_paper_trash_v3/` và đạt tối thiểu 3.500 ảnh mỗi lớp; số lượng và toàn bộ quy trình ở [`report/data_preparation_report.md`](../data_preparation_report.md). Không nâng số bằng augmentation hoặc ảnh trùng.

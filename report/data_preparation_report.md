# Báo cáo xây dựng bộ dữ liệu phân loại rác

**Ngày hoàn thành:** 06/12/2026  
**Đề tài:** Thu thập, làm sạch và tổ chức dữ liệu ảnh cho bài toán phân loại rác

## 1. Mục tiêu

Bộ dữ liệu ảnh được xây dựng gồm sáu lớp `cardboard`, `glass`, `metal`, `paper`, `plastic` và `trash`. Quy trình gồm chuẩn hóa ảnh, rà soát nhãn `paper` và `trash`, bổ sung ảnh từ các nguồn có thông tin giấy phép, với mục tiêu tối thiểu 3.500 ảnh cho mỗi lớp dùng trong huấn luyện.

## 2. Các bộ dữ liệu được tổ chức

### 2.1. TrashNet gốc

Bộ [TrashNet của Gary Thung và Mindy Yang](https://github.com/garythung/trashnet) được tải từ kho công bố của nhóm tác giả. Sau khi loại tệp hệ thống AppleDouble không phải ảnh, bộ có 2.527 ảnh JPEG thuộc sáu lớp:

| Lớp | Số ảnh |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |
| **Tổng** | **2.527** |

Bộ dữ liệu được lưu tại `data/raw/trashnet/` để tách biệt bản TrashNet gốc. Đây không phải nguồn nền trực tiếp của dataset gộp ở mục 2.2.

### 2.2. Dataset gộp dùng cho huấn luyện

Dataset gộp gồm 22.750 ảnh và được lưu tại `data/raw/waste_merged_paper_trash_v3/`. Quá trình xây dựng ban đầu sử dụng một bộ dữ liệu curated 23.156 ảnh, tổng hợp từ [TrashBusters/combined](https://huggingface.co/datasets/TrashBusters/combined), 881 ảnh cardboard/glass từ [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) và 33 ảnh tự thu thập được ghép thủ công vào bộ curated. 

Các lớp cardboard, glass, metal và plastic được kế thừa từ bộ curated. Hai lớp paper và trash được lọc theo nhãn phụ, sau đó bổ sung từ RealWaste, Mendeley Recyclable Waste, NexTech14 và CLICK. Số ảnh cuối của từng lớp được trình bày tại mục 5.

### 2.3. Bộ ảnh `real`

Thư mục `data/raw/real/` giữ riêng 33 ảnh tự thu thập để phân biệt nhóm ảnh này với các nguồn khác; phân bố gồm cardboard 5, glass 5, metal 7, paper 5, plastic 5 và trash 6. Các ảnh này đã được ghép thủ công vào bộ curated 23.156 ảnh trước khi tạo dataset gộp. Vì vậy, 33 ảnh không được tính thêm lần nữa như một nguồn bổ sung độc lập; các ảnh còn lại sau bước lọc nằm trong số liệu dataset cuối.

## 3. Làm sạch nhãn paper và trash

Các tên nhãn phụ được lấy từ trường `original_label` trong metadata của bộ curated, không phải nhãn do mô hình suy đoán. Dataset card của [TrashBusters/combined](https://huggingface.co/datasets/TrashBusters/combined) mô tả việc quy đổi nhãn từ nhiều bộ nguồn về sáu lớp chung và lưu lại `source_dataset` cùng `original_label`. Mã xử lý đối chiếu các chuỗi nhãn gốc với danh sách loại bỏ.

Việc loại nhãn không đồng nghĩa đã xác nhận bằng quan sát từng ảnh rằng vật thể không phải rác. Với `E_Paper Cups`, tên nhãn cho biết nguồn xếp nhóm ảnh vào paper cups, nhưng bản thân tên không chứng minh cốc làm hoàn toàn từ giấy hoặc đã được thải bỏ. Vì vậy nhóm này bị loại khỏi lớp `paper`; ảnh không được chuyển sang `trash`. Các nhóm cốc, hộp xốp và bao bì nhiều lớp cũng bị loại khỏi paper do độ chắc chắn về vật liệu thấp. `A_Foods` và `H_Porcelin` bị loại khỏi trash vì tên nhãn nguồn không xác nhận trạng thái thải bỏ. Đây là quyết định lọc bảo thủ theo metadata nguồn, không phải kết luận sau khi rà thủ công từng ảnh.

### 3.1. Lớp paper

Năm nhãn phụ được loại bỏ: `S_Tetra Pak` (431 ảnh), `paper_cups` (284), `E_Paper Cups` (261), `styrofoam_cups` (247) và `styrofoam_food_containers` (230). Sau khi loại các nhóm này còn 2.580 ảnh. Khử ảnh gần trùng làm giảm thêm 15 ảnh, còn **2.565 ảnh nền paper** trước khi bổ sung các nguồn mới.

### 3.2. Lớp trash

Hai nhãn phụ được loại bỏ: `A_Foods` (1.525 ảnh) và `H_Porcelin` (324 ảnh). Sau khi loại còn 2.184 ảnh; khử ảnh gần trùng giảm thêm 5 ảnh, còn **2.179 ảnh nền trash** trước khi bổ sung nguồn mới.

Các nhãn như `food_waste`, `biological`, `eggshells`, `tea_bags` và `B_Animal Dead Body` không bị loại trong lần xử lý này. Vì vậy, lớp `trash` vẫn còn một số nhóm cần được rà soát thêm nếu phạm vi đề tài yêu cầu chỉ nhận diện rác sinh hoạt vô cơ.

## 4. Bổ sung dữ liệu và xử lý trùng lặp

### 4.1. UCI RealWaste và Mendeley Recyclable Waste

[UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) cung cấp ảnh được chụp trong bối cảnh bãi chôn lấp. Các nhãn Food Organics, Miscellaneous Trash, Textile Trash và Vegetation được ánh xạ vào `trash`; nhãn gốc được lưu trong manifest để truy vết. Bộ [Recyclable Waste Image Dataset trên Mendeley](https://data.mendeley.com/datasets/h5pxbsdz4m/1) chỉ được dùng ở phần ảnh chụp tại Calheta Waste Management Facility. Các ảnh gia đình và đô thị không được chọn vì bối cảnh không đủ chứng minh vật thể đã bị thải bỏ.

Sau khử trùng, phần bổ sung từ hai nguồn này gồm **504 ảnh paper** (500 RealWaste và 4 Calheta) và **1.657 ảnh trash**. UCI RealWaste và bản ghi Mendeley công bố giấy phép CC BY 4.0.

### 4.2. NexTech14

Ảnh từ [NexTech14 Waste Dataset](https://data.mendeley.com/datasets/p6hgv27jh4/1) được lọc để chỉ giữ các tệp gốc có tên theo dạng `paper-N.jpg` hoặc `trash-N.jpg`. Các biến thể augmentation có hậu tố `_aug` không được tính là ảnh độc lập. Sau lọc và khử trùng, giữ **105 ảnh paper** và **113 ảnh trash**. Nguồn công bố giấy phép CC BY-NC 4.0; điều kiện phi thương mại áp dụng cho các ảnh lấy từ NexTech14.

### 4.3. CLICK Trash

[CLICK Trash Dataset](https://data.mendeley.com/datasets/htcvvz6fm2/1) gồm ảnh ngoài trời kèm polygon. Các nhãn Crumbled Paper, Paper Cup và Paper Pack xuất hiện trong 388 cảnh. Bounding box của vật thể được mở rộng thêm 8% làm vùng đệm để tạo crop phân loại paper; sau lọc trùng còn **377 crop**.

Để bổ sung trash, seed 42 được dùng để chọn tối đa 160 cảnh có annotation rác nhưng không có annotation giấy. Sau lọc, **160 ảnh trash** được giữ lại, tránh đưa cùng cảnh vào cả hai lớp. Bản ghi Mendeley nêu CC BY 4.0, trong khi README của bản mirror ghi giấy phép chưa được bổ sung. Sự khác biệt này được lưu trong metadata; cần kiểm tra điều kiện của nguồn trước khi phân phối lại dữ liệu.

### 4.4. Ánh xạ nhãn phụ từ nguồn bổ sung

Các nhãn nguồn được lấy từ trường nhãn gốc hoặc annotation của từng bộ dữ liệu, sau đó ánh xạ về sáu lớp đích theo quy tắc xử lý. Đây là chuẩn hóa dựa trên metadata và bối cảnh nguồn, không phải kết quả nhận diện tự động hay rà soát thủ công từng ảnh. Số lượng trong bảng là số ảnh được giữ sau lọc và khử trùng.

| Nguồn | Nhãn nguồn | Nhãn đích | Ảnh giữ lại |
|---|---|---|---:|
| UCI RealWaste | `Paper` | paper | 500 |
| Mendeley Recyclable Waste (Calheta) | `Paper` | paper | 4 |
| NexTech14 | `paper` | paper | 105 |
| CLICK | `Crumbled Paper` | paper | 122 crop |
| CLICK | `Paper Cup` | paper | 55 crop |
| CLICK | `Paper Pack` | paper | 200 crop |
| UCI RealWaste | `Food Organics` | trash | 409 |
| UCI RealWaste | `Miscellaneous Trash` | trash | 494 |
| UCI RealWaste | `Textile Trash` | trash | 318 |
| UCI RealWaste | `Vegetation` | trash | 436 |
| NexTech14 | `trash` | trash | 113 |
| CLICK | Cảnh có annotation rác, không có annotation giấy | trash | 160 ảnh |

Các nhãn nguồn `Food Organics`, `Miscellaneous Trash`, `Textile Trash` và `Vegetation` được ánh xạ vào `trash` vì ảnh được chụp tại bãi chôn lấp và thể hiện vật liệu đã thải bỏ. Nhãn CLICK `Paper Cup` có rủi ro nhiễu về vật liệu do một số cốc có lớp phủ hoặc cấu tạo nhiều lớp; các crop này được giữ vì annotation xác định giấy và ảnh thuộc cảnh rác ngoài trời. Đây là nhóm cần được rà soát thêm nếu yêu cầu phân loại thành phần vật liệu chính xác.

### 4.5. Chuẩn hóa và khử trùng

Ảnh bổ sung được chuẩn hóa thành JPEG RGB kích thước 256×256 pixel. Với paper và trash, pHash 64-bit được dùng để so sánh ảnh trong cùng lớp; ảnh có khoảng cách Hamming không quá 5 so với ảnh đã chọn bị loại. Các biến thể augmentation bị loại trước khi tính số lượng. Sau khi xuất, số lượng ảnh trong manifest được đối chiếu với thư mục lớp và hash SHA-256 đầu ra được kiểm tra để phát hiện tệp trùng.

## 5. Kết quả cuối cùng

| Lớp | Nền sau lọc | RealWaste + Calheta | NexTech14 | CLICK | Tổng ảnh |
|---|---:|---:|---:|---:|---:|
| cardboard | 3.678 | — | — | — | **3.678** |
| glass | 3.667 | — | — | — | **3.667** |
| metal | 3.712 | — | — | — | **3.712** |
| paper | 2.565 | 504 | 105 | 377 crop | **3.551** |
| plastic | 4.033 | — | — | — | **4.033** |
| trash | 2.179 | 1.657 | 113 | 160 ảnh | **4.109** |
| **Tổng** |  |  |  |  | **22.750** |

Mỗi lớp đạt tối thiểu 3.500 ảnh. Lớp có số lượng thấp nhất là paper với 3.551 ảnh, cao hơn ngưỡng 51 ảnh. Manifest tại `report/dataset_metadata/waste_merged_paper_trash_v3/manifest.csv` lưu nhãn, nguồn, giấy phép, đường dẫn nguồn, hash và ghi chú xử lý cho từng ảnh. Báo cáo máy đọc được lưu trong cùng thư mục.

## 6. Cấu trúc dữ liệu và mã nguồn

```text
data/raw/
├── trashnet/                         # 2.527 ảnh TrashNet gốc
├── real/                             # 33 ảnh mẫu, tách biệt
└── waste_merged_paper_trash_v3/      # 22.750 ảnh dùng cho huấn luyện

data/splits/                         # train.txt, val.txt, test.txt, split_meta.json

src/data/                             # Mã nguồn xử lý và nạp dữ liệu
report/dataset_metadata/waste_merged_paper_trash_v3/
                                      # Manifest, số liệu và ghi chú giấy phép
```

Mã nguồn xử lý được lưu trong `src/data/`, gồm `prepare_trashnet6.py` để dựng bộ nền curated; `build_waste_context_filtered.py` là phiên bản thử nghiệm; `build_waste_verified_context_v2.py` xử lý ảnh RealWaste và Calheta; `build_waste_merged_paper_trash_v3.py` ghép và lọc các nguồn cho dataset cuối; `dataset.py` đọc ảnh và tạo DataLoader. Cấu hình hiện tại trỏ dữ liệu huấn luyện tới `data/raw/waste_merged_paper_trash_v3/` và lưu split tại `data/splits/`.

Các thư mục ảnh nguồn, archive tải về, cache và bộ trung gian được xóa sau khi hoàn tất quá trình tạo dataset để tránh giữ các bản sao không cần thiết. Vì vậy, để dựng lại từ đầu cần tải lại nguồn theo các liên kết ở mục 4. Quy trình cần archive Mendeley Recyclable Waste và NexTech14; CLICK được đọc từ mirror trực tuyến. Các script và thông tin về nguồn, giấy phép, số lượng cùng phương pháp lọc vẫn được giữ trong dự án. Split hiện có được chuyển nguyên trạng vào `data/splits/`; DataLoader sẽ tạo lại nếu thông tin split không khớp với dataset hoặc cấu hình.

## 7. Giấy phép và giới hạn

Dataset gộp chứa ảnh từ nhiều nguồn và không có một giấy phép chung áp dụng cho toàn bộ tập. UCI RealWaste và Mendeley Recyclable Waste công bố CC BY 4.0; NexTech14 công bố CC BY-NC 4.0; giấy phép CLICK có khác biệt giữa bản ghi Mendeley và README của bản mirror. Manifest ghi nguồn và giấy phép theo từng ảnh để hỗ trợ truy xuất. Khi sử dụng hoặc phân phối lại, cần tuân thủ điều kiện của nguồn tương ứng; đặc biệt, ảnh NexTech14 bị giới hạn phi thương mại.

Một số giới hạn cần lưu ý:

- Bộ `real` giữ bản riêng của 33 ảnh tự thu thập đã được ghép vào bộ curated. Khi thống kê hoặc ghép dữ liệu tiếp, cần tránh cộng lại các ảnh này lần thứ hai.
- Bộ nền curated ban đầu không còn được lưu thành thư mục riêng; dataset cuối vẫn chứa các ảnh đã chọn từ bộ nền đó. Tái tạo đầy đủ cần tải lại các nguồn gốc.
- Các nhãn phụ sinh học còn trong `trash` chưa được rà soát đầy đủ.
- CLICK cần xác minh giấy phép trước khi phân phối lại do thông tin giữa bản ghi và bản mirror chưa thống nhất.
- Bộ TrashNet gốc mất cân bằng lớp rõ rệt; lớp trash chỉ có 137 ảnh. Không nên xem riêng bộ này là bộ huấn luyện cân bằng.

## 8. Tài liệu nguồn

1. [TrashNet — Gary Thung và Mindy Yang](https://github.com/garythung/trashnet).
2. [TrashBusters/combined](https://huggingface.co/datasets/TrashBusters/combined).
3. [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste).
4. [Recyclable Waste Image Dataset — Mendeley Data](https://data.mendeley.com/datasets/h5pxbsdz4m/1).
5. [NexTech14 Waste Dataset — Mendeley Data](https://data.mendeley.com/datasets/p6hgv27jh4/1).
6. [CLICK Trash Dataset — Mendeley Data](https://data.mendeley.com/datasets/htcvvz6fm2/1).


"""Generate a clean, simple, black-and-white Times New Roman Word submission note (.docx)
for Group 38 (MAT3562), strictly 2 A4 pages:
  - ONLY the first 2 sections:
      1. Bảng tỉ lệ đóng góp các thành viên (Khánh 33,34%, Thắng 33,33%, Tài 33,33%)
      2. Bảng giải trình 3 yêu cầu (thứ tự mới):
         (1) Xác định miền phân loại rác (kiểm tra & phân loại thực tế 15.925 ảnh train.txt)
         (2) Đặc điểm phù hợp ảnh rác nhưng không phù hợp ảnh tổng quát (tập trung NGUYÊN NHÂN, gọn kết quả)
         (3) Xây dựng bộ dữ liệu ảnh gây nhầm lẫn (confusing_waste_v1)
  - Pure B&W, Times New Roman, no STT, no Vị trí đối chiếu, no Ngày hoàn thiện/Hạn nộp,
    no signature column/block, no 'Tổng cộng 100%' row.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DOCX = PROJECT_ROOT / "report" / "Ghi_chu_Nhom38_MAT3562_BW.docx"
FALLBACK_DOCX = PROJECT_ROOT / "report" / "Ghi_chu_Nhom38_MAT3562_BW_v2.docx"
FONT = "Times New Roman"
BLACK = RGBColor(0x00, 0x00, 0x00)


def set_cell_margins(cell, top=65, bottom=65, left=85, right=85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders_bw(table, sz: str = "6") -> None:
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f'  <w:right w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>'
            f"</w:tblBorders>"
        )
    )


def set_bottom_rule(paragraph, sz: str = "8") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pPr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="{sz}" w:space="5" w:color="000000"/>'
            f"</w:pBdr>"
        )
    )


def set_row_cant_split(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def set_row_header(row) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def set_col_widths(table, widths_cm: list[float]) -> None:
    table.autofit = False
    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for old in list(tblGrid):
            tblGrid.remove(old)
        for w in widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(w * 567)))
            tblGrid.append(gc)
    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)
            tcPr = cell._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:tcW")):
                tcPr.remove(old)
            tcW = OxmlElement("w:tcW")
            tcW.set(qn("w:w"), str(int(w * 567)))
            tcW.set(qn("w:type"), "dxa")
            tcPr.append(tcW)


def add_run(p, text: str, bold=False, italic=False, size=10.0):
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.color.rgb = BLACK
    r._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    r._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    r._element.rPr.rFonts.set(qn("w:cs"), FONT)
    return r


def add_section_heading(doc: Document, text: str, space_before: float = 10.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    add_run(p, text, bold=True, size=12.5)


def main() -> None:
    doc = Document()

    # Comfortable A4 margins (printable width = 21.0 - 3.2 = 17.8 cm)
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.3)
    sec.bottom_margin = Cm(1.25)
    sec.left_margin = Cm(1.6)
    sec.right_margin = Cm(1.6)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = BLACK
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    # Simple B&W header
    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_after = Pt(3)
    add_run(p_uni, "ĐẠI HỌC QUỐC GIA HÀ NỘI – TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN", bold=True, size=11.0)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(3)
    add_run(p_title, "GHI CHÚ GIAO NỘP ĐỒ ÁN", bold=True, size=16.0)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(9)
    set_bottom_rule(p_sub, sz="8")
    add_run(p_sub, "Học phần: MAT3562 – Thị giác máy tính  |  Nhóm 38  |  GVHD: Thầy Hà Mạnh Toàn", italic=True, size=11.0)

    p_topic = doc.add_paragraph()
    p_topic.paragraph_format.space_before = Pt(3)
    p_topic.paragraph_format.space_after = Pt(3)
    p_topic.paragraph_format.line_spacing = 1.22
    p_topic.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_run(p_topic, "Đề tài: ", bold=True, size=10.8)
    add_run(
        p_topic,
        "Nghiên cứu phát triển mô hình ResNet-18 kết hợp cơ chế Attention (SMM, CBAM, ECA), Grad-CAM trong phân loại rác thải và ứng dụng EcoSort AI.",
        size=10.8,
    )

    # ==================================================================
    # PHẦN 1: BẢNG TỈ LỆ ĐÓNG GÓP CÁC THÀNH VIÊN
    # ==================================================================
    add_section_heading(doc, "1. Bảng tỉ lệ đóng góp các thành viên", space_before=9.0)

    contrib = doc.add_table(rows=4, cols=4)
    contrib.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders_bw(contrib, "6")

    c_headers = ["Mã sinh viên", "Họ và tên", "Nhiệm vụ chính thực hiện", "Tỉ lệ đóng góp"]
    set_row_header(contrib.rows[0])
    set_row_cant_split(contrib.rows[0])
    for j, h in enumerate(c_headers):
        cell = contrib.cell(0, j)
        set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        add_run(p, h, bold=True, size=10.3)

    members = [
        (
            "24001675",
            "Nguyễn Quang Khánh",
            "Xây dựng và rà soát miền dữ liệu hai giai đoạn, làm sạch nhãn và khử trùng lặp; thực nghiệm đối chứng hai miền và kiểm chứng tốc độ học ft_lr; tổng hợp báo cáo.",
            "33,34%",
        ),
        (
            "24001701",
            "Phạm Đức Thắng",
            "Thiết kế và huấn luyện ResNet-18 tích hợp Attention (SMM, CBAM, ECA) với khởi tạo Identity; đánh giá hiệu chỉnh xác suất (Temperature Scaling) và độ bền; dựng video demo.",
            "33,33%",
        ),
        (
            "24001695",
            "Phạm Ngọc Tài",
            "Xây dựng bộ dữ liệu ảnh gây nhầm lẫn confusing_waste_v1 (G0–G8), phân tích Grad-CAM định tính và định lượng; đóng gói ứng dụng EcoSort AI; biên tập slide thuyết trình.",
            "33,33%",
        ),
    ]
    for i, (msv, name, task, pct) in enumerate(members, start=1):
        row = contrib.rows[i]
        set_row_cant_split(row)
        aligns = [
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.JUSTIFY,
            WD_ALIGN_PARAGRAPH.CENTER,
        ]
        for j, (val, al) in enumerate(zip([msv, name, task, pct], aligns)):
            cell = row.cells[j]
            set_cell_margins(cell, top=68, bottom=68, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = al
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.18
            add_run(p, val, bold=False, size=10.0)

    set_col_widths(contrib, [2.4, 3.6, 9.4, 2.4])

    # ==================================================================
    # PHẦN 2: BẢNG GIẢI TRÌNH 3 YÊU CẦU (THỨ TỰ MỚI)
    # ==================================================================
    add_section_heading(doc, "2. Bảng giải trình các nội dung cập nhật theo yêu cầu bổ sung của giảng viên", space_before=11.0)

    exp = doc.add_table(rows=4, cols=2)
    exp.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders_bw(exp, "6")

    e_headers = [
        "Yêu cầu bổ sung của giảng viên",
        "Nội dung đã thực hiện và giải trình chi tiết",
    ]
    set_row_header(exp.rows[0])
    set_row_cant_split(exp.rows[0])
    for j, h in enumerate(e_headers):
        cell = exp.cell(0, j)
        set_cell_margins(cell, top=65, bottom=65, left=85, right=85)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        add_run(p, h, bold=True, size=10.3)

    exp_rows = [
        (
            "Xác định rõ miền phân loại rác của bài toán (tiêu chí xác định đối tượng thuộc miền phân loại, phân biệt với sản phẩm mới mua hoặc còn nguyên đang sử dụng).",
            [
                ("Định hướng miền bài toán: ", "Vì mô hình đã được huấn luyện trên tập dữ liệu gộp đa nguồn, miền hiện tại của bài toán tập trung vào nhận diện vật liệu thuộc 6 nhóm (cardboard, glass, metal, paper, plastic, trash) thay vì chỉ phân biệt đã vứt bỏ hay chưa. Do đó, các vật còn nguyên như chai nước hoặc lon nước mới mua vẫn được mô hình phân loại theo đúng loại vật liệu tương ứng."),
                ("Miền mô hình phân loại tốt nhất: ", "Đánh giá trên tập Test Stage 2 (N = 3.413) cho thấy mô hình hoạt động tốt nhất trên ảnh vật thể đơn lẻ, nền đồng nhất hoặc bối cảnh bãi chôn lấp và ngoài trời rõ ràng — cụ thể realwaste_uci đạt 97,66% (lỗi 2,34%), click_trash_mendeley đạt 96,67% (lỗi 3,33%) và garbage_dataset đạt 92,19% (lỗi 7,81%). Ngược lại, độ chính xác thấp hơn trên ảnh sản phẩm gia dụng sạch hoặc bối cảnh kệ hàng phức tạp (household_garbage: 87,21%, lỗi 12,79%; tricascade: 88,67%, lỗi 11,33%), cảnh đa vật thể chồng lấn và các vật liệu trong suốt hoặc phản quang mạnh (plastic, glass, metal)."),
            ],
        ),
        (
            "Bổ sung thực nghiệm làm rõ những đặc điểm, phép tăng cường dữ liệu và thiết lập siêu tham số phù hợp đặc thù với ảnh rác thải nhưng không phù hợp với ảnh tổng quát.",
            [
                ("1. Xoay trực giao và lật dọc (VFlip + Rot 0°/90°/180°/270°): ", "Rác thải rơi nằm ngổn ngang nên không có hướng trọng lực trời trên – đất dưới (chênh màu trên–dưới của ảnh tổng quát cao gấp 2,40× ảnh rác, p < 10⁻¹⁴). Nhờ đó lật dọc và xoay bội số 90° không gây mờ nội suy giúp tạo thêm góc nhìn thực tế và cải thiện kết quả trên rác, trong khi lại tạo ảnh phi tự nhiên làm giảm hiệu năng trên ảnh tổng quát."),
                ("2. Tốc độ học tinh chỉnh ft_lr = 0,01: ", "Ảnh tổng quát (Imagenette-6) nằm cùng miền ImageNet nên đặc trưng pretrained đã phù hợp sẵn: đóng băng thân mạng cho kết quả tốt nhất, mở khóa ở mọi tốc độ học đều gây quên đặc trưng. Ngược lại, phân loại rác là bài toán vật liệu có domain gap lớn so với ImageNet nên đóng băng hoặc ft_lr nhỏ (1e-4) không đủ thích nghi, cần ft_lr = 0,01 kèm warm-up để cập nhật sâu bộ lọc kết cấu bề mặt."),
                ("3. Làm mờ nhẹ GaussianBlur 3×3: ", "Ảnh rác chứa vùng lóa sáng và phản quang cao gấp 3,87× ảnh tổng quát (nhựa trong, thủy tinh, kim loại bóng) kèm nhiễu nén JPEG trên nền trơn. Làm mờ nhẹ đóng vai trò điều chuẩn bề mặt giúp giảm quá khớp vào đốm lóa giả trên rác, nhưng lại làm nhòa chi tiết ngữ nghĩa ở ảnh tự nhiên tổng quát. Mờ quá mạnh vẫn làm giảm cả hai miền."),
                ("4. Cơ chế chú ý CBAM (L4 / L3): ", "Với ảnh rác, mô hình phải tách vật thể khỏi nền nhiễu và tập trung vào vùng phản xạ hoặc vân bề mặt đặc trưng nên hai nhánh kênh và không gian của CBAM phát huy rõ tác dụng. Với ảnh tổng quát, ResNet-18 gốc đã gần bão hòa nên thêm Attention hầu như không cải thiện. Riêng SMM trong mã nguồn hiện gộp trung bình toàn cục thành cổng kênh nên chưa vượt rõ CBAM."),
                ("5. Phép chuẩn ảnh tổng quát kém hiệu quả trên rác: ", "Cắt sâu Crop(0,08; 1,0) có lợi trên ảnh tổng quát vì một mảng nhỏ vẫn đủ nhận diện loài hoặc vật thể, nhưng trên rác dễ cắt trúng nền trống hoặc mất hình khối 3D phân biệt nhựa với thủy tinh. Biến dạng sắc độ Hue/Sat mạnh cũng gây hại cho rác nặng hơn vì màu sắc là dấu hiệu vật liệu trực tiếp (giấy trắng so với bìa carton nâu, đồng so với nhôm)."),
            ],
        ),
        (
            "Xây dựng bộ dữ liệu ảnh gây nhầm lẫn nhằm kiểm thử độ bền, ranh giới phân lớp và hành vi của mô hình trong các tình huống khó thực tế.",
            [
                ("Đã xây dựng bộ confusing_waste_v1 (3.051 ảnh, tách biệt hoàn toàn khỏi tập huấn luyện và đánh giá chuẩn), gồm 3 tầng:", ""),
                ("Tầng A — 141 ảnh lỗi tự nhiên (G0_all4_wrong_natural): ", "Toàn bộ 141 ảnh Test Stage 2 bị cả 4 mô hình đoán sai đồng loạt, kèm phiếu gán nhãn đôi dual_annotation_sheet.csv để rà soát ảnh mơ hồ và nhiễu nhãn nguồn."),
                ("Tầng B — Khung ảnh chụp thật (B_real_captured): ", "Chuẩn bị sẵn cấu trúc thư mục 6 lớp rác cùng lớp ảnh ngoài miền (ood_non_waste) và hướng dẫn CAPTURE_CHECKLIST.md để bổ sung ảnh chụp thực tế bằng điện thoại."),
                ("Tầng C — 8 nhóm biến đổi có kiểm soát (seed = 2826, từ 360 ảnh đúng ≥ 90%): ", "G1 lóa sáng và giảm bão hòa (360 ảnh); G2 mất hoặc ám màu (360 ảnh); G3 mờ và nén JPEG nặng (360 ảnh); G4 cận cảnh mất khối 3D (360 ảnh); G5 lật dọc và xoay 90°–180° (360 ảnh); G6 ghép đa vật thể khác lớp có nhãn phụ (150 ảnh); G7 cặp nền trắng gốc và hoán đổi sang nền bãi rác hoặc ngoài trời bằng GrabCut (180 cặp cùng tập che vật thể bg-only); G8 ảnh ngoài miền rác từ Imagenette-6 val (240 ảnh)."),
                ("Điểm chính khi kiểm thử 3 checkpoint Stage 2 cục bộ: ", "Mô hình giảm mạnh nhất ở G3 mờ/JPEG và G1 lóa sáng; khi đổi nền sang bãi rác (G7), tỉ lệ vật tái chế bị đoán thành trash tăng từ 0% lên 29–44% (khi che hẳn vật thể còn 64–66%), xác nhận hiện tượng học đường tắt phông nền. Khi hiệu chỉnh bằng Temperature Scaling, lỗi tự tin ≥ 99% giảm từ 62 xuống 6 (CBAM L3), 79 xuống 2 (CBAM L4), 74 xuống 9 (SMM L4), và tỉ lệ cảnh báo ảnh ngoài rác G8 tăng từ 13,3% lên 47,5%. Các hạn chế gồm GrabCut cắt lẹm ảnh trong suốt hoặc phản quang và checkpoint SMM L3 Stage 2 chưa tải tệp .pt từ Kaggle đã được ghi rõ trong báo cáo."),
            ],
        ),
    ]

    for i, (req, bullets) in enumerate(exp_rows, start=1):
        row = exp.rows[i]
        set_row_cant_split(row)

        c0 = row.cells[0]
        set_cell_margins(c0, top=75, bottom=75, left=80, right=80)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_after = Pt(0)
        p0.paragraph_format.line_spacing = 1.2
        add_run(p0, req, bold=False, size=9.8)

        c1 = row.cells[1]
        set_cell_margins(c1, top=70, bottom=70, left=90, right=90)
        c1.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        for bi, (lead, body) in enumerate(bullets):
            pb = c1.paragraphs[0] if bi == 0 else c1.add_paragraph()
            pb.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pb.paragraph_format.space_before = Pt(0 if bi == 0 else 3.2)
            pb.paragraph_format.space_after = Pt(0)
            pb.paragraph_format.line_spacing = 1.18
            add_run(pb, lead, bold=True, size=9.55)
            if body:
                add_run(pb, body, bold=False, size=9.55)

    set_col_widths(exp, [4.3, 13.5])

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    target = OUT_DOCX
    try:
        doc.save(target)
    except PermissionError:
        target = FALLBACK_DOCX
        doc.save(target)
    print("Saved:", target, "| Size KB:", round(target.stat().st_size / 1024, 1))


if __name__ == "__main__":
    main()

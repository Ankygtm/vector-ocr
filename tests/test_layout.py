"""Test layout reconstruction, relative line grouping, column analysis, and tables."""

from vector_ocr.layout import LayoutProcessor
from vector_ocr.schemas import OCRRegion


def test_ocr_region_geometry_properties():
    r = OCRRegion(text="Test", bbox=[10, 20, 110, 60])
    assert r.x1 == 10
    assert r.y1 == 20
    assert r.x2 == 110
    assert r.y2 == 60
    assert r.width == 100
    assert r.height == 40
    assert r.cx == 60.0
    assert r.cy == 40.0


def test_ocr_region_spatial_helpers():
    r1 = OCRRegion(text="A", bbox=[10, 20, 110, 60])
    r2 = OCRRegion(text="B", bbox=[50, 40, 150, 80])
    r3 = OCRRegion(text="C", bbox=[200, 100, 300, 140])

    assert r1.vertical_overlap(r2) == 20  # y: [40, 60]
    assert r1.horizontal_overlap(r2) == 60  # x: [50, 110]
    assert r1.vertical_overlap_ratio(r2) == 0.5
    assert r1.horizontal_overlap_ratio(r2) == 0.6
    assert r1.horizontal_gap(r3) == 90  # 200 - 110
    assert r1.vertical_gap(r3) == 40  # 100 - 60
    assert round(r1.center_distance(r2), 2) > 0


def test_group_lines_relative_geometry():
    processor = LayoutProcessor()
    # Line 1 (large font 40px height at y=100)
    r1 = OCRRegion(text="Name of Candidate:", bbox=[50, 100, 250, 140])
    r2 = OCRRegion(text="BISHAL TIWARI", bbox=[270, 102, 450, 141])
    r3 = OCRRegion(text="License No:", bbox=[500, 99, 620, 139])
    r4 = OCRRegion(text="ATPL(A) 482", bbox=[640, 101, 780, 142])

    # Line 2 (at y=160)
    r5 = OCRRegion(text="Aircraft Type:", bbox=[50, 160, 200, 200])
    r6 = OCRRegion(text="A320", bbox=[220, 162, 300, 198])

    # Shuffled input
    lines = processor.group_lines([r6, r3, r1, r5, r4, r2])

    assert len(lines) == 2
    assert [r.text for r in lines[0]] == [
        "Name of Candidate:",
        "BISHAL TIWARI",
        "License No:",
        "ATPL(A) 482",
    ]
    assert [r.text for r in lines[1]] == ["Aircraft Type:", "A320"]


def test_group_blocks_whitespace_separation():
    processor = LayoutProcessor()
    # Block 1 (Header)
    r1 = OCRRegion(text="HEADER TITLE", bbox=[50, 20, 300, 50])

    # Block 2 (Body after large gap)
    r2 = OCRRegion(text="Paragraph line 1", bbox=[50, 150, 250, 175])
    r3 = OCRRegion(text="Paragraph line 2", bbox=[50, 185, 250, 210])

    lines = processor.group_lines([r1, r2, r3])
    blocks = processor.group_blocks(lines)

    assert len(blocks) == 2
    assert blocks[0].text == "HEADER TITLE"
    assert "Paragraph line 1\nParagraph line 2" in blocks[1].text


def test_multi_column_detection():
    processor = LayoutProcessor()
    # Left column (x in 50..250)
    col1_r1 = OCRRegion(text="Col 1 Row 1", bbox=[50, 50, 200, 70])
    col1_r2 = OCRRegion(text="Col 1 Row 2", bbox=[50, 80, 200, 100])
    col1_r3 = OCRRegion(text="Col 1 Row 3", bbox=[50, 110, 200, 130])

    # Right column (x in 400..600)
    col2_r1 = OCRRegion(text="Col 2 Row 1", bbox=[400, 52, 550, 72])
    col2_r2 = OCRRegion(text="Col 2 Row 2", bbox=[400, 82, 550, 102])
    col2_r3 = OCRRegion(text="Col 2 Row 3", bbox=[400, 112, 550, 132])

    page_res = processor.process_page(
        [col1_r1, col2_r1, col1_r2, col2_r2, col1_r3, col2_r3],
        image_size=(800, 600),
    )

    # Reading order should read Column 1 top-to-bottom first, then Column 2
    texts = [r.text for r in page_res.regions]
    assert texts[:3] == ["Col 1 Row 1", "Col 1 Row 2", "Col 1 Row 3"]
    assert texts[3:] == ["Col 2 Row 1", "Col 2 Row 2", "Col 2 Row 3"]


def test_table_grid_detection_and_reconstruction():
    processor = LayoutProcessor()
    # 3 rows with 3 aligned columns
    r1_c1 = OCRRegion(text="Item", bbox=[50, 100, 150, 120])
    r1_c2 = OCRRegion(text="Qty", bbox=[200, 100, 250, 120])
    r1_c3 = OCRRegion(text="Price", bbox=[300, 100, 380, 120])

    r2_c1 = OCRRegion(text="Apple", bbox=[50, 130, 150, 150])
    r2_c2 = OCRRegion(text="5", bbox=[200, 130, 250, 150])
    r2_c3 = OCRRegion(text="$10.00", bbox=[300, 130, 380, 150])

    r3_c1 = OCRRegion(text="Orange", bbox=[50, 160, 150, 180])
    r3_c2 = OCRRegion(text="2", bbox=[200, 160, 250, 180])
    r3_c3 = OCRRegion(text="$4.00", bbox=[300, 160, 380, 180])

    page_res = processor.process_page(
        [r1_c1, r1_c2, r1_c3, r2_c1, r2_c2, r2_c3, r3_c1, r3_c2, r3_c3],
        image_size=(600, 400),
    )

    assert len(page_res.tables) == 1
    table = page_res.tables[0]
    assert len(table["rows"]) == 3
    assert len(table["columns"]) == 3
    assert table["rows"][1]["cells"][0]["text"] == "Apple"
    assert table["rows"][1]["cells"][1]["text"] == "5"
    assert table["rows"][1]["cells"][2]["text"] == "$10.00"


def test_key_value_extraction():
    processor = LayoutProcessor()
    r1 = OCRRegion(text="Invoice Number:", bbox=[10, 10, 120, 30])
    r2 = OCRRegion(text="INV-9988", bbox=[130, 10, 220, 30])
    r3 = OCRRegion(text="Total: $120.50", bbox=[10, 50, 150, 70])

    page_res = processor.process_page([r1, r2, r3], page_number=1, image_size=(500, 500))

    assert page_res.key_values.get("Invoice Number") == "INV-9988"
    assert page_res.key_values.get("Total") == "$120.50"


def test_checkbox_extraction_text_patterns():
    processor = LayoutProcessor()
    r1 = OCRRegion(text="[X] I agree to the Terms", bbox=[20, 30, 200, 50])
    r2 = OCRRegion(text="[ ] Send newsletter", bbox=[20, 60, 180, 80])
    r3 = OCRRegion(text="☑ Nepali Citizen", bbox=[20, 90, 160, 110])
    r4 = OCRRegion(text="☐ Foreign National", bbox=[20, 120, 170, 140])

    page_res = processor.process_page([r1, r2, r3, r4], page_number=1, image_size=(400, 400))

    cb_dict = {cb.label: cb.checked for cb in page_res.checkboxes}
    assert cb_dict.get("I agree to the Terms") is True
    assert cb_dict.get("Send newsletter") is False
    assert cb_dict.get("Nepali Citizen") is True
    assert cb_dict.get("Foreign National") is False


def test_checkbox_extraction_adjacent_regions():
    processor = LayoutProcessor()
    # Checkbox symbol in one region, label in the next
    r1 = OCRRegion(text="[X]", bbox=[50, 50, 70, 70])
    r2 = OCRRegion(text="Full-Time Employment", bbox=[80, 50, 220, 70])
    r3 = OCRRegion(text="[ ]", bbox=[250, 50, 270, 70])
    r4 = OCRRegion(text="Part-Time Employment", bbox=[280, 50, 420, 70])

    page_res = processor.process_page([r1, r2, r3, r4], page_number=1, image_size=(500, 200))

    cb_dict = {cb.label: cb.checked for cb in page_res.checkboxes}
    assert cb_dict.get("Full-Time Employment") is True
    assert cb_dict.get("Part-Time Employment") is False


def test_checkbox_extraction_visual():
    from PIL import Image, ImageDraw

    processor = LayoutProcessor()
    img = Image.new("RGB", (300, 100), color="white")
    draw = ImageDraw.Draw(img)

    # Draw checked box at [20, 20, 40, 40]
    draw.rectangle([20, 20, 40, 40], outline="black", width=2)
    draw.line([24, 30, 30, 36], fill="black", width=2)
    draw.line([30, 36, 38, 24], fill="black", width=2)

    # Draw unchecked box at [20, 60, 40, 80]
    draw.rectangle([20, 60, 40, 80], outline="black", width=2)

    r1 = OCRRegion(text="Option A", bbox=[50, 20, 150, 40])
    r2 = OCRRegion(text="Option B", bbox=[50, 60, 150, 80])

    page_res = processor.process_page([r1, r2], page_number=1, image_size=(300, 100), image=img)

    cb_dict = {cb.label: cb.checked for cb in page_res.checkboxes}
    assert cb_dict.get("Option A") is True
    assert cb_dict.get("Option B") is False


def test_normalize_regions_vertical_column():
    processor = LayoutProcessor()
    # Surrounding normal regions of height ~20
    r1 = OCRRegion(text="Row 1", bbox=[50, 100, 200, 120])
    r2 = OCRRegion(text="Row 2", bbox=[50, 130, 200, 150])
    r3 = OCRRegion(text="Row 3", bbox=[50, 160, 200, 180])

    # Tall vertical column with 3 characters (e.g. SSS) spanning y: 100..180 (height 80)
    col_r = OCRRegion(text="SSS", bbox=[300, 100, 330, 180])

    normalized = processor.normalize_regions([r1, r2, r3, col_r])
    assert len(normalized) == 6  # 3 rows + 3 split S chars
    s_chars = [r for r in normalized if r.text == "S"]
    assert len(s_chars) == 3
    assert s_chars[0].bbox == [300, 100, 330, 126]
    assert s_chars[1].bbox == [300, 126, 330, 153]
    assert s_chars[2].bbox == [300, 153, 330, 180]


def test_pilot_line_check_real_document():
    processor = LayoutProcessor()
    regions = [
        OCRRegion(text="FORM OM-D/C/03", bbox=[903, 89, 1048, 117]),
        OCRRegion(text="PILOT LINE CHECK", bbox=[833, 128, 1048, 154]),
        OCRRegion(text="Name of Candidate: BISHAL TIWARI", bbox=[53, 297, 453, 345]),
        OCRRegion(text="License No:", bbox=[798, 305, 882, 328]),
        OCRRegion(text="ATPL(A) 482", bbox=[813, 325, 980, 355]),
        OCRRegion(text="Aircraft Type: ATR 72-500 ☐ ATR 42-320", bbox=[53, 415, 411, 442]),
        OCRRegion(text="FLIGHT OPERATION", bbox=[52, 803, 224, 826]),
        # Number column
        OCRRegion(text="2", bbox=[72, 836, 90, 856]),
        OCRRegion(text="3", bbox=[73, 860, 91, 880]),
        OCRRegion(text="4", bbox=[73, 885, 91, 905]),
        OCRRegion(text="5", bbox=[73, 908, 92, 929]),
        # Description column
        OCRRegion(text="Cockpit Preparation, Briefing", bbox=[128, 831, 326, 855]),
        OCRRegion(text="Start & Taxi", bbox=[128, 857, 212, 880]),
        OCRRegion(text="Take Off", bbox=[127, 881, 193, 905]),
        OCRRegion(
            text="Climb (ability to use various climb techniques)", bbox=[129, 903, 435, 927]
        ),
        # Merged assessment column across 4 rows (height 100)
        OCRRegion(text="SSSS", bbox=[886, 830, 927, 930]),
    ]

    page_res = processor.process_page(regions, page_number=1, image_size=(1194, 1600))

    # Key values
    assert "BISHAL TIWARI" in page_res.key_values.get("Name of Candidate", "")
    assert "ATPL(A) 482" in page_res.key_values.get("License No", "")

    # Checkboxes
    cb_labels = [cb.label for cb in page_res.checkboxes]
    assert any("ATR" in label for label in cb_labels)

    # Flight operation rows
    flight_lines = [
        " ".join(r.text for r in line) for block in page_res.blocks for line in block.lines
    ]
    cockpit_line = next(
        (line_text for line_text in flight_lines if "Cockpit Preparation" in line_text), None
    )
    assert cockpit_line is not None
    assert "2" in cockpit_line and "S" in cockpit_line


def test_checkbox_extraction_left_labels():
    from PIL import Image, ImageDraw

    processor = LayoutProcessor()
    img = Image.new("RGB", (600, 200), color="white")
    draw = ImageDraw.Draw(img)

    # Label Captain at [50, 50, 120, 70], unchecked box at [130, 48, 155, 72]
    draw.rectangle([130, 48, 155, 72], outline="black", width=2)

    # Label F/O at [180, 50, 220, 70], checked box with tick mark at [230, 48, 255, 72]
    draw.rectangle([230, 48, 255, 72], outline="black", width=2)
    draw.line([234, 58, 242, 66], fill="black", width=2)
    draw.line([242, 66, 252, 52], fill="black", width=2)

    r1 = OCRRegion(text="Captain", bbox=[50, 50, 120, 70])
    r2 = OCRRegion(text="F/O", bbox=[180, 50, 220, 70])

    page_res = processor.process_page([r1, r2], page_number=1, image_size=(600, 200), image=img)

    assert len(page_res.checkboxes) == 2
    cb_captain = next((cb for cb in page_res.checkboxes if cb.associated_text == "Captain"), None)
    cb_fo = next((cb for cb in page_res.checkboxes if cb.associated_text == "F/O"), None)

    assert cb_captain is not None
    assert cb_captain.checked is False
    assert cb_captain.type == "checkbox"

    assert cb_fo is not None
    assert cb_fo.checked is True
    assert cb_fo.type == "checkbox"

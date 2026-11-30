import argparse
import base64
import csv
import html
import json
import re
from pathlib import Path

# ============================================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = ROOT_DIR / "progress_results"
LOG_DIR = ROOT_DIR / "logs"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

METRICS_FILE = REPORT_DIR / "metrics_summary.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. MÔ TẢ CÁC GIAI ĐOẠN PIPELINE
# ============================================================

STEP_GUIDES = {
    "EDA": {
        "title": "Exploratory Data Analysis - Phân tích dữ liệu",
        "purpose": "Khảo sát cấu trúc dữ liệu, phân bố các thuộc tính và mối quan hệ giữa các biến.",
        "input": "Tập dữ liệu customer_shopping_behavior.csv trong data/raw.",
        "method": "Đọc dữ liệu, kiểm tra thông tin tổng quan, phân tích dữ liệu bất thường, tương quan và trực quan hóa dữ liệu.",
        "output": "Các thống kê mô tả và biểu đồ giúp hiểu đặc điểm tập dữ liệu."
    },
    "PREPROCESSING": {
        "title": "Data Preprocessing - Tiền xử lý dữ liệu",
        "purpose": "Làm sạch và chuyển đổi dữ liệu để phù hợp với quá trình huấn luyện Machine Learning.",
        "input": "Dữ liệu mua sắm khách hàng sau giai đoạn EDA.",
        "method": "Làm sạch dữ liệu, xử lý biến đầu vào và chia dữ liệu thành Train và Test.",
        "output": "Các tập X_train, X_test, y_train và y_test được lưu trong data/processed."
    },
    "TRAINING": {
        "title": "Model Training - Huấn luyện mô hình",
        "purpose": "Xây dựng các mô hình dự đoán số tiền mua sắm của khách hàng.",
        "input": "Dữ liệu X_train, y_train và cấu hình trong config.yaml.",
        "method": "Huấn luyện Linear Regression, Decision Tree, Random Forest và XGBoost.",
        "output": "Các mô hình đã huấn luyện được lưu trong thư mục models."
    },
    "EVALUATION": {
        "title": "Model Evaluation - Đánh giá mô hình",
        "purpose": "Đánh giá và so sánh khả năng dự đoán của các mô hình trên tập Train và Test.",
        "input": "Các mô hình đã huấn luyện cùng X_train, X_test, y_train và y_test.",
        "method": "Dự đoán trên hai tập dữ liệu, tính MAE, MSE, RMSE, R2 và tạo biểu đồ Diagnostic.",
        "output": "Bảng metrics và các biểu đồ đánh giá mô hình."
    }
}


# ============================================================
# 3. ĐỌC TRACKING, LOG VÀ METRICS
# ============================================================

def load_progress(run_id):
    path = RESULT_DIR / f"progress_{run_id}.json"

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file tracking: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


def load_log(run_id):
    path = LOG_DIR / f"pipeline_{run_id}.log"

    if not path.exists():
        return "Không tìm thấy file log."

    return path.read_text(encoding="utf-8")


def load_metrics(run_id):
    if not METRICS_FILE.exists():
        return []

    with open(
        METRICS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "Run_ID" not in reader.fieldnames:
            print("[WARNING] Metrics chưa có cột Run_ID.")
            return []

        return [
            row for row in reader
            if row.get("Run_ID", "").strip() == str(run_id)
        ]


def get_latest_run():
    runs = []

    for path in RESULT_DIR.glob("progress_*.json"):
        try:
            progress = json.loads(path.read_text(encoding="utf-8"))

            if progress.get("status") == "SUCCESS":
                runs.append(path)

        except (json.JSONDecodeError, OSError):
            continue

    if not runs:
        raise FileNotFoundError("Không tìm thấy Pipeline SUCCESS.")

    latest = max(runs, key=lambda p: p.stat().st_mtime)
    return latest.stem.replace("progress_", "", 1)


# ============================================================
# 4. CÁC HÀM HỖ TRỢ
# ============================================================

def format_value(value):
    if value is None:
        return "N/A"

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            default=str
        )

    return str(value)


def get_step_guide(step_name):
    name = str(step_name).upper().replace(" ", "_")

    for key, guide in STEP_GUIDES.items():
        if key in name:
            return guide

    return {
        "title": str(step_name),
        "purpose": "Thực hiện chức năng tương ứng trong Pipeline.",
        "input": "Dữ liệu được chuyển từ giai đoạn trước.",
        "method": "Thực hiện xử lý theo logic được cài đặt.",
        "output": "Kết quả của giai đoạn tương ứng."
    }


def get_best_model(metrics):
    best_model = None
    best_rmse = None

    for item in metrics:
        try:
            rmse = float(item.get("Test RMSE"))
        except (ValueError, TypeError):
            continue

        if best_rmse is None or rmse < best_rmse:
            best_rmse = rmse
            best_model = item.get("Mô hình", "Unknown")

    if best_model is None:
        return "Chưa có dữ liệu", None

    return best_model, best_rmse


def get_images(run_id):
    base_dir = FIGURE_DIR / str(run_id)

    groups = {
        "EDA": base_dir / "eda",
        "Preprocessing": base_dir / "preprocessing",
        "Training": base_dir / "training",
        "Evaluation": base_dir / "evaluation"
    }

    result = {}

    for name, folder in groups.items():
        if folder.exists():
            result[name] = sorted(
                list(folder.glob("*.png"))
                + list(folder.glob("*.jpg"))
                + list(folder.glob("*.jpeg"))
            )
        else:
            result[name] = []

    return result


def build_image_description(image_path):
    name = image_path.stem

    descriptions = {
        "correlation_heatmap":
            "Ma trận nhiệt thể hiện mức độ tương quan giữa các thuộc tính. Màu sắc giúp nhận biết các cặp biến có tương quan mạnh hoặc yếu.",

        "outlier_boxplots":
            "Biểu đồ Boxplot thể hiện phân bố dữ liệu và các giá trị ngoại lệ của những thuộc tính được khảo sát.",

        "timeseries_trends":
            "Biểu đồ thể hiện xu hướng thay đổi của dữ liệu theo thời gian, giúp quan sát các biến động trong hoạt động mua sắm.",

        "top_products":
            "Biểu đồ thể hiện các sản phẩm hoặc nhóm sản phẩm có số lượng mua cao, giúp nhận biết những mặt hàng nổi bật.",

        "train_test_distribution":
            "Biểu đồ so sánh số lượng mẫu dữ liệu trong tập Train và Test.",

        "feature_mean_overview":
            "Biểu đồ thể hiện giá trị trung bình của các đặc trưng trong tập dữ liệu Train.",

        "target_distribution_summary":
            "Biểu đồ thể hiện phân bố của biến mục tiêu sau khi thực hiện biến đổi log1p.",

        "training_configuration":
            "Biểu đồ thể hiện các thông số cấu hình được sử dụng trong quá trình huấn luyện mô hình.",

        "trained_models_overview":
            "Biểu đồ tổng quan các mô hình đã được huấn luyện và lưu trữ.",

        "diagnostic_linear_regression":
            "Biểu đồ đánh giá Linear Regression thông qua mối quan hệ giữa giá trị thực tế, giá trị dự đoán và phần dư.",

        "diagnostic_decision_tree":
            "Biểu đồ đánh giá Decision Tree thông qua mối quan hệ giữa giá trị thực tế, giá trị dự đoán và phần dư.",

        "diagnostic_random_forest":
            "Biểu đồ đánh giá Random Forest thông qua mối quan hệ giữa giá trị thực tế, giá trị dự đoán và phần dư.",

        "diagnostic_xgboost":
            "Biểu đồ đánh giá XGBoost thông qua mối quan hệ giữa giá trị thực tế, giá trị dự đoán và phần dư."
    }

    description = descriptions.get(
        name,
        "Biểu đồ minh họa kết quả của giai đoạn tương ứng trong Pipeline."
    )

    return {
        "title": re.sub(r"[_\-]+", " ", name).title(),
        "filename": image_path.name,
        "description": description
    }


# ============================================================
# 5. TẠO NỘI DUNG BÁO CÁO DUY NHẤT
# ============================================================

def build_report_content(run_id, progress, metrics, log_content):

    steps = progress.get("steps", [])
    images = get_images(run_id)
    best_model, best_rmse = get_best_model(metrics)

    lines = [
        "# BÁO CÁO THỰC NGHIỆM LAB02",
        "",
        "## 1. Thông tin lần chạy",
        "",
        f"- Run ID: `{run_id}`",
        f"- Project: {progress.get('project', 'N/A')}",
        f"- Trạng thái: **{progress.get('status', 'UNKNOWN')}**",
        f"- Thời gian bắt đầu: {progress.get('started_at', 'N/A')}",
        f"- Thời gian kết thúc: {progress.get('finished_at', 'N/A')}",
        "",
        "## 2. Tổng quan Pipeline",
        "",
        "EDA → Preprocessing → Training → Evaluation",
        "",
        "Pipeline thực hiện lần lượt các giai đoạn phân tích dữ liệu, "
        "tiền xử lý, huấn luyện và đánh giá mô hình.",
        "",
        "## 3. Tiến trình thực hiện",
        "",
        "| STT | Bước thực hiện | Trạng thái | Thời gian (s) |",
        "|---:|---|---|---:|"
    ]

    for index, step in enumerate(steps, 1):
        lines.append(
            f"| {index} | {step.get('step', 'Unknown')} "
            f"| {step.get('status', 'UNKNOWN')} "
            f"| {step.get('duration_seconds', 'N/A')} |"
        )

    lines.extend([
        "",
        "## 4. Giải thích các giai đoạn",
        ""
    ])

    for index, step in enumerate(steps, 1):
        guide = get_step_guide(step.get("step", ""))

        lines.extend([
            f"### 4.{index}. {guide['title']}",
            "",
            f"**Mục đích:** {guide['purpose']}",
            "",
            f"**Input:** {guide['input']}",
            "",
            f"**Cách thực hiện:** {guide['method']}",
            "",
            f"**Output:** {guide['output']}",
            "",
            f"**Trạng thái thực tế:** {step.get('status', 'UNKNOWN')}",
            "",
            "**Input tracking thực tế:**",
            "",
            "```json",
            format_value(step.get("input")),
            "```",
            "",
            "**Output tracking thực tế:**",
            "",
            "```json",
            format_value(step.get("output")),
            "```",
            ""
        ])

        if step.get("error"):
            lines.extend([
                f"**Lỗi:** {step['error']}",
                ""
            ])

    lines.extend([
        "## 5. Kết quả đánh giá mô hình",
        ""
    ])

    if metrics:
        columns = list(metrics[0].keys())

        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")

        for item in metrics:
            values = [
                str(item.get(col, "")).replace("|", "\\|")
                for col in columns
            ]
            lines.append("| " + " | ".join(values) + " |")
    else:
        lines.append("Chưa có dữ liệu metrics cho Run_ID này.")

    lines.extend([
        "",
        "## 6. Mô hình tốt nhất",
        "",
        f"- Mô hình: **{best_model}**",
        f"- Test RMSE: **{best_rmse if best_rmse is not None else 'N/A'}**",
        "",
        "Mô hình tốt nhất được xác định dựa trên Test RMSE. "
        "Giá trị RMSE càng thấp thì sai số dự đoán trên tập Test càng nhỏ.",
        "",
        "## 7. Biểu đồ và giải thích kết quả",
        ""
    ])

    total_images = sum(len(items) for items in images.values())

    if total_images:
        group_index = 0

        for group_name, image_paths in images.items():
            if not image_paths:
                continue

            group_index += 1

            lines.extend([
                f"### 7.{group_index}. {group_name}",
                ""
            ])

            for image_path in image_paths:
                info = build_image_description(image_path)

                relative_path = image_path.relative_to(
                    REPORT_DIR
                ).as_posix()

                lines.extend([
                    f"#### {info['title']}",
                    "",
                    f"![{info['title']}]({relative_path})",
                    "",
                    f"**Tên file:** `{info['filename']}`",
                    "",
                    f"**Ý nghĩa biểu đồ:** {info['description']}",
                    ""
                ])
    else:
        lines.append("Chưa có biểu đồ cho lần chạy này.")

    lines.extend([
        "",
        "## 8. Nhật ký thực thi",
        "",
        "Log ghi lại quá trình thực hiện Pipeline, "
        "bao gồm thông tin các giai đoạn và lỗi nếu có.",
        "",
        "```text",
        log_content,
        "```",
        "",
        "---",
        "",
        "Báo cáo được tạo tự động từ dữ liệu tracking, "
        "metrics, biểu đồ và log của Lab02."
    ])

    return "\n".join(lines)


# ============================================================
# 6. CHUYỂN MARKDOWN SANG HTML
# ============================================================

def markdown_to_html(content):

    lines = content.splitlines()
    result = []
    in_code = False
    in_table = False
    in_list = False

    def inline_format(text):
        text = html.escape(text)

        text = re.sub(
            r"`(.*?)`",
            r"<code>\1</code>",
            text
        )

        text = re.sub(
            r"\*\*(.*?)\*\*",
            r"<strong>\1</strong>",
            text
        )

        text = re.sub(
            r"!\[(.*?)\]\((.*?)\)",
            r'<img alt="\1" src="\2">',
            text
        )

        return text

    for line in lines:

        if line.startswith("```"):
            if in_table:
                result.append("</table>")
                in_table = False

            if in_list:
                result.append("</ul>")
                in_list = False

            if in_code:
                result.append("</code></pre>")
            else:
                result.append("<pre><code>")

            in_code = not in_code
            continue

        if in_code:
            result.append(html.escape(line))
            continue

        if line.startswith("|") and line.endswith("|"):

            if in_list:
                result.append("</ul>")
                in_list = False

            if re.match(r"^\|[\s|:-]+\|$", line):
                continue

            cells = [
                cell.strip()
                for cell in line.strip("|").split("|")
            ]

            if not in_table:
                result.append("<table>")
                in_table = True
                result.append("<tr>")

                for cell in cells:
                    result.append(
                        f"<th>{inline_format(cell)}</th>"
                    )

                result.append("</tr>")
            else:
                result.append("<tr>")

                for cell in cells:
                    result.append(
                        f"<td>{inline_format(cell)}</td>"
                    )

                result.append("</tr>")

            continue

        if in_table:
            result.append("</table>")
            in_table = False

        if line.startswith("# "):
            tag = "h1"
            text = line[2:]
        elif line.startswith("## "):
            tag = "h2"
            text = line[3:]
        elif line.startswith("### "):
            tag = "h3"
            text = line[4:]
        elif line.startswith("#### "):
            tag = "h4"
            text = line[5:]
        else:
            tag = None
            text = line

        if tag:
            if in_list:
                result.append("</ul>")
                in_list = False

            result.append(
                f"<{tag}>{inline_format(text)}</{tag}>"
            )

        elif line.startswith("- "):
            if not in_list:
                result.append("<ul>")
                in_list = True

            result.append(
                f"<li>{inline_format(line[2:])}</li>"
            )

        elif line.strip():
            if in_list:
                result.append("</ul>")
                in_list = False

            result.append(
                f"<p>{inline_format(line)}</p>"
            )

    if in_table:
        result.append("</table>")

    if in_list:
        result.append("</ul>")

    if in_code:
        result.append("</code></pre>")

    return "\n".join(result)


def generate_html(content, run_id):

    body = markdown_to_html(content)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>Báo cáo Lab02 - {html.escape(str(run_id))}</title>

<style>
body {{
    font-family: Arial, sans-serif;
    max-width: 1100px;
    margin: 30px auto;
    padding: 0 25px;
    line-height: 1.7;
    color: #222;
}}

h1, h2 {{
    border-bottom: 1px solid #ddd;
    padding-bottom: 8px;
}}

h3, h4 {{
    color: #263b5a;
}}

table {{
    border-collapse: collapse;
    width: 100%;
    margin: 15px 0;
}}

th, td {{
    border: 1px solid #ddd;
    padding: 9px;
    text-align: left;
}}

th {{
    background: #f1f1f1;
}}

img {{
    display: block;
    max-width: 100%;
    height: auto;
    margin: 15px auto;
}}

pre {{
    background: #f5f5f5;
    padding: 12px;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    border-radius: 5px;
}}

code {{
    overflow-wrap: anywhere;
}}

@media print {{
    img {{
        max-width: 100%;
    }}
}}
</style>
</head>

<body>
{body}
</body>
</html>
"""


# ============================================================
# 7. CHUYỂN MARKDOWN SANG PDF
# ============================================================

def generate_pdf(content, output_path):

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image,
        Preformatted
    )
    from xml.sax.saxutils import escape

    # Font tiếng Việt

    font_regular = "Helvetica"
    font_bold = "Helvetica-Bold"

    font_candidates = [
        (
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf")
        ),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        )
    ]

    for regular, bold in font_candidates:
        if regular.exists():
            try:
                pdfmetrics.registerFont(
                    TTFont("VietnameseFont", str(regular))
                )
                font_regular = "VietnameseFont"

                if bold.exists():
                    pdfmetrics.registerFont(
                        TTFont("VietnameseFontBold", str(bold))
                    )
                    font_bold = "VietnameseFontBold"
                else:
                    font_bold = font_regular

                break

            except Exception:
                continue

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=landscape(A4),
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName=font_bold,
        fontSize=18,
        leading=24,
        alignment=1,
        spaceAfter=18
    ))

    styles.add(ParagraphStyle(
        name="ReportHeading",
        parent=styles["Heading2"],
        fontName=font_bold,
        fontSize=13,
        leading=17,
        spaceBefore=12,
        spaceAfter=8
    ))

    styles.add(ParagraphStyle(
        name="ReportBody",
        parent=styles["BodyText"],
        fontName=font_regular,
        fontSize=9,
        leading=13,
        spaceAfter=6
    ))

    styles.add(ParagraphStyle(
        name="ReportSmall",
        parent=styles["BodyText"],
        fontName=font_regular,
        fontSize=7,
        leading=9
    ))

    story = []
    lines = content.splitlines()

    def add_paragraph(text, style="ReportBody"):
        story.append(
            Paragraph(text, styles[style])
        )

    def add_image(image_path):
        path = (REPORT_DIR / image_path).resolve()

        if not path.exists():
            add_paragraph(
                f"Không tìm thấy hình ảnh: {escape(image_path)}"
            )
            return

        img = Image(str(path))

        max_width = landscape(A4)[0] - 3 * cm
        max_height = 11 * cm

        scale = min(
            max_width / img.imageWidth,
            max_height / img.imageHeight,
            1
        )

        img.drawWidth *= scale
        img.drawHeight *= scale

        story.append(img)
        story.append(Spacer(1, 8))

    def add_table(table_lines):
        rows = []

        for line in table_lines:
            if re.match(r"^\|[\s|:-]+\|$", line):
                continue

            cells = [
                cell.strip()
                for cell in line.strip("|").split("|")
            ]

            rows.append([
                Paragraph(
                    escape(cell),
                    styles["ReportSmall"]
                )
                for cell in cells
            ])

        if not rows:
            return

        table = Table(rows, repeatRows=1)

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTNAME", (0, 0), (-1, -1), font_regular),
            ("PADDING", (0, 0), (-1, -1), 5)
        ]))

        story.append(table)
        story.append(Spacer(1, 10))

    index = 0

    while index < len(lines):
        line = lines[index].strip()

        if not line:
            index += 1
            continue

        # Code block

        if line.startswith("```"):
            code_lines = []
            index += 1

            while index < len(lines):
                if lines[index].strip().startswith("```"):
                    break

                code_lines.append(lines[index])
                index += 1

            story.append(
                Preformatted(
                    "\n".join(code_lines),
                    styles["Code"]
                )
            )

            story.append(Spacer(1, 8))
            index += 1
            continue

        # Markdown table

        if line.startswith("|"):
            table_lines = []

            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1

            add_table(table_lines)
            continue

        # Image

        image_match = re.match(
            r"!\[(.*?)\]\((.*?)\)",
            line
        )

        if image_match:
            add_image(image_match.group(2))
            index += 1
            continue

        # Headings

        if line.startswith("# "):
            add_paragraph(
                escape(line[2:]),
                "ReportTitle"
            )

        elif line.startswith("## "):
            add_paragraph(
                escape(line[3:]),
                "ReportHeading"
            )

        elif line.startswith("### "):
            add_paragraph(
                escape(line[4:]),
                "ReportHeading"
            )

        elif line.startswith("#### "):
            add_paragraph(
                escape(line[5:]),
                "ReportBody"
            )

        elif line == "---":
            story.append(Spacer(1, 10))

        else:
            text = escape(line)

            text = re.sub(
                r"`(.*?)`",
                r"<font name='Courier'>\1</font>",
                text
            )

            text = re.sub(
                r"\*\*(.*?)\*\*",
                r"<b>\1</b>",
                text
            )

            if line.startswith("- "):
                text = "• " + text[2:]

            add_paragraph(text)

        index += 1

    document.build(story)


# ============================================================
# 8. TẠO BAO CÁO
# ============================================================

def generate_report(run_id, progress):

    print("=" * 55)
    print("BẮT ĐẦU TẠO BÁO CÁO LAB02")
    print("=" * 55)

    metrics = load_metrics(run_id)
    log_content = load_log(run_id)

    print(f"[INFO] Run ID: {run_id}")
    print(f"[INFO] Số bước Pipeline: {len(progress.get('steps', []))}")
    print(f"[INFO] Số dòng metrics: {len(metrics)}")

    images = get_images(run_id)

    for group_name, image_paths in images.items():
        print(f"[INFO] {group_name}: {len(image_paths)} biểu đồ")

    # Tên file báo cáo

    markdown_path = REPORT_DIR / f"report_{run_id}.md"
    html_path = REPORT_DIR / f"report_{run_id}.html"
    pdf_path = REPORT_DIR / f"report_{run_id}.pdf"

    # Tạo nội dung duy nhất

    content = build_report_content(
        run_id,
        progress,
        metrics,
        log_content
    )

    # Xuất Markdown

    markdown_path.write_text(
        content,
        encoding="utf-8"
    )

    print(f"[DONE] Markdown: {markdown_path}")

    # Xuất HTML từ cùng nội dung Markdown

    html_content = generate_html(content, run_id)

    html_path.write_text(
        html_content,
        encoding="utf-8"
    )

    print(f"[DONE] HTML: {html_path}")

    # Xuất PDF từ cùng nội dung Markdown

    try:
        generate_pdf(content, pdf_path)
        print(f"[DONE] PDF: {pdf_path}")

    except Exception as error:
        print(f"[WARNING] Không thể tạo PDF: {error}")

    print("\n[DONE] TẠO BÁO CÁO HOÀN TẤT")

    result = {
        "markdown": markdown_path,
        "html": html_path
    }

    if pdf_path.exists():
        result["pdf"] = pdf_path

    return result


# ============================================================
# 9. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Tạo báo cáo Markdown, HTML và PDF cho Lab02."
    )

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run ID cần tạo báo cáo."
    )

    args = parser.parse_args()

    try:
        run_id = args.run_id or get_latest_run()

        progress = load_progress(run_id)

        generate_report(run_id, progress)

    except Exception as error:
        print(f"[ERROR] Không thể tạo báo cáo: {error}")
        raise


if __name__ == "__main__":
    main()

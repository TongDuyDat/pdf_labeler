import config
import streamlit as st
from pathlib import Path
from models import PageLabel, OCRLabelItem
from pdf_processor import pdf_to_images, crop_line_image, crop_polygon_image
from ocr_processor import OCRLabeler
from label_storage import LabelStorage
from dataset_export import DatasetExporter
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os
from streamlit_drawable_canvas import st_canvas
from streamlit_image_zoom import image_zoom
from streamlit_javascript import st_javascript
from components.canvas_editor import canvas_editor
import json

import logging
logging.getLogger("pdf2image").setLevel(logging.ERROR)
logging.basicConfig(level=logging.DEBUG, filename='pdf_labeler.log', format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
loger = logging.getLogger(__name__)
# --- Streamlit App Configuration ---


st.set_page_config(page_title="PDF OCR Labeler", layout="wide")

# Session state initialization
if 'page_labels' not in st.session_state:
    st.session_state.page_labels = []
if 'current_page' not in st.session_state:
    st.session_state.current_page = 0
if 'selected_item' not in st.session_state:
    st.session_state.selected_item = 0
if 'output_folder' not in st.session_state:
    st.session_state.output_folder = "output"
if 'show_overlay' not in st.session_state:
    st.session_state.show_overlay = True
if 'edit_mode' not in st.session_state:
    st.session_state.edit_mode = False
if 'ocr_html_result' not in st.session_state:
    st.session_state.ocr_html_result = None  # (filename, html_bytes)

@st.cache_resource
def get_structure_model():
    from paddleocr import PPStructureV3
    from config import TABLE_OCR_CONFIG
    return PPStructureV3(**TABLE_OCR_CONFIG)


def _markdown_to_html(content: str, title: str = "PDF OCR Result") -> str:
    import re
    def convert_table(block: str) -> str:
        lines = [l for l in block.strip().splitlines() if l.strip()]
        if len(lines) < 2:
            return block
        headers = [h.strip() for h in lines[0].strip("|").split("|")]
        rows = []
        for row_line in lines[2:]:
            rows.append([c.strip() for c in row_line.strip("|").split("|")])
        th = "".join(f"<th>{h}</th>" for h in headers)
        tr_rows = "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{th}</tr></thead><tbody>{tr_rows}</tbody></table>"

    table_pattern = re.compile(r"(\|.+\|\n\|[-| :]+\|\n(?:\|.+\|\n?)+)", re.MULTILINE)
    processed = table_pattern.sub(lambda m: convert_table(m.group(0)), content)

    lines_out = []
    for line in processed.splitlines():
        s = line.strip()
        if s.startswith("<"):
            lines_out.append(line)
        elif s.startswith("## "):
            lines_out.append(f"<h2>{s[3:]}</h2>")
        elif s.startswith("# "):
            lines_out.append(f"<h1>{s[2:]}</h1>")
        elif s:
            lines_out.append(f"<p>{s}</p>")
        else:
            lines_out.append("")

    html_body = "\n".join(lines_out)
    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: sans-serif; padding: 2rem; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 1rem; }}
    th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left; }}
    th {{ background-color: #f2f2f2; }}
    h2 {{ margin-top: 2rem; border-bottom: 1px solid #ddd; }}
  </style>
</head>
<body>
{html_body}
</body>
</html>"""


def draw_bbox_on_image(image_path: str, items: list, selected_idx: int = -1, show_overlay: bool = True, show_text: bool = True):
    """Vẽ polygon bbox và OCR text lên ảnh"""
    img = Image.open(image_path).convert('RGB')
    
    if show_overlay:
        draw = ImageDraw.Draw(img)
        
        # Load Vietnamese-compatible font
        font = None
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",  # Linux Noto
            "C:/Windows/Fonts/arial.ttf",  # Windows
            "C:/Windows/Fonts/segoeui.ttf",  # Windows Segoe
        ]
        for font_path in font_paths:
            try:
                font = ImageFont.truetype(font_path, 14)
                break
            except:
                continue
        if font is None:
            font = ImageFont.load_default()
        
        for i, item in enumerate(items):
            polygon = item.bbox  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            color = "red" if i == selected_idx else "green"
            
            # Convert to tuple format for polygon drawing
            if polygon and len(polygon) >= 4:
                points = [(p[0], p[1]) for p in polygon]
                draw.polygon(points, outline=color)
                
                # Label with item ID
                draw.text((points[0][0], points[0][1]-15), f"#{item.item_id}", fill=color, font=font)
                
                # Show OCR text next to bbox (truncated)
                if show_text and item.ocr_text:
                    text_preview = item.ocr_text[:30] + "..." if len(item.ocr_text) > 30 else item.ocr_text
                    # Position text to the right of bbox
                    text_x = max(p[0] for p in points) + 5
                    text_y = points[0][1]
                    draw.text((text_x, text_y), text_preview, fill=color, font=font)
    
    return img

def get_canvas_initial_drawing(polygon):
    """Convert polygon to canvas initial drawing format"""
    if not polygon or len(polygon) < 4:
        return None
    
    # Create a path for the polygon
    path_data = f"M {polygon[0][0]} {polygon[0][1]} "
    for p in polygon[1:]:
        path_data += f"L {p[0]} {p[1]} "
    path_data += "Z"
    
    return {
        "version": "4.4.0",
        "objects": [{
            "type": "path",
            "path": [[point[0], point[1]] for point in polygon],
            "stroke": "red",
            "strokeWidth": 2,
            "fill": "",
        }]
    }

# --- Sidebar: Input ---
st.sidebar.header("📁 Input")

# Upload PDF files
uploaded_files = st.sidebar.file_uploader(
    "Upload PDF Files",
    type=['pdf'],
    accept_multiple_files=True,
    help="Drag & drop hoặc click để chọn files PDF",
    
)

# Output folder
# output_folder = st.sidebar.text_input("Output Folder", st.session_state.output_folder)
output_folder = config.OUTPUT_DIR
st.session_state.output_folder = output_folder

if st.sidebar.button("� Process PDFs"):
    if not uploaded_files:
        st.sidebar.error("Vui lòng upload ít nhất 1 file PDF!")
    else:
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save uploaded files to temp directory
        temp_dir = tempfile.mkdtemp()
        pdf_files = []
        for uploaded_file in uploaded_files:
            file_path = os.path.join(temp_dir, uploaded_file.name)
            with open(file_path, 'wb') as f:
                f.write(uploaded_file.getbuffer())
            pdf_files.append(Path(file_path))
        
        labeler = OCRLabeler()
        all_labels = []
        
        progress = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        for i, pdf_file in enumerate(pdf_files):
            status_text.text(f"Processing: {pdf_file.name}")
            
            # Project directory
            project_dir = output_path / pdf_file.stem
            project_dir.mkdir(parents=True, exist_ok=True)
            
            # Convert PDF to images
            images_dir = project_dir / "images"
            image_paths = pdf_to_images(str(pdf_file), str(images_dir))
            
            # Initialize storage
            storage = LabelStorage(str(project_dir))
            
            # Process each page
            for page_id, img_path in enumerate(image_paths):
                page_label = labeler.process_page(
                    img_path, str(pdf_file), page_id, str(project_dir)
                )
                all_labels.append(page_label)
                
                # Save label
                storage.save_page_label(page_label)
            
            progress.progress((i + 1) / len(pdf_files))
        
        st.session_state.page_labels = all_labels
        status_text.text("")
        st.sidebar.success(f"✅ Đã xử lý {len(pdf_files)} PDF, {len(all_labels)} pages")

# --- Sidebar: Load existing ---
st.sidebar.header("📂 Load Existing")

# Scan for available projects
output_path = Path(output_folder)
available_projects = []
if output_path.exists():
    for project_dir in output_path.iterdir():
        if project_dir.is_dir() and (project_dir / "labels").exists():
            available_projects.append(project_dir.name)

if available_projects:
    selected_projects = st.sidebar.multiselect(
        "Chọn PDF để load",
        available_projects,
        default=[]
    )
    
    if st.sidebar.button("🔄 Load Selected"):
        if selected_projects:
            all_labels = []
            for project_name in selected_projects:
                project_dir = output_path / project_name
                storage = LabelStorage(str(project_dir))
                all_labels.extend(storage.load_all_labels())
            st.session_state.page_labels = all_labels
            st.session_state.current_page = 0
            st.session_state.selected_item = 0
            st.sidebar.success(f"✅ Loaded {len(all_labels)} pages from {len(selected_projects)} PDFs")
        else:
            st.sidebar.warning("⚠️ Chưa chọn PDF nào")
else:
    st.sidebar.info("Chưa có PDF nào được xử lý trong output folder")

# --- Sidebar: OCR to HTML ---
st.sidebar.header("🌐 OCR → HTML")

ocr_html_file = st.sidebar.file_uploader(
    "Upload PDF để xuất HTML",
    type=["pdf"],
    key="ocr_html_uploader",
    help="Upload PDF, hệ thống sẽ OCR và trả về file HTML"
)

if st.sidebar.button("🚀 Run OCR & Export HTML", disabled=ocr_html_file is None):
    import tempfile, fitz
    from pathlib import Path

    with st.sidebar.status("Đang xử lý OCR...", expanded=True) as status:
        try:
            model = get_structure_model()

            # Lưu file upload tạm
            suffix = Path(ocr_html_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(ocr_html_file.getbuffer())
                pdf_path = tmp.name

            doc = fitz.open(pdf_path)
            all_markdown = []

            for page_num in range(len(doc)):
                status.write(f"Trang {page_num + 1}/{len(doc)}...")
                page = doc[page_num]
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))

                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as img_tmp:
                    pix.save(img_tmp.name)
                    img_path = img_tmp.name

                try:
                    result = model.predict(img_path)
                    page_parts = []
                    if result:
                        for res in result:
                            try:
                                md = res.markdown.get("markdown_texts", "")
                                if md:
                                    page_parts.append(str(md))
                            except Exception:
                                page_parts.append(str(res))
                    if page_parts:
                        all_markdown.append(f"## Trang {page_num + 1}\n\n" + "\n\n".join(page_parts))
                finally:
                    try:
                        os.remove(img_path)
                    except Exception:
                        pass

            doc.close()
            os.remove(pdf_path)

            markdown_content = "\n\n".join(all_markdown)
            html_bytes = _markdown_to_html(
                markdown_content,
                title=Path(ocr_html_file.name).stem
            ).encode("utf-8")

            st.session_state.ocr_html_result = (
                Path(ocr_html_file.name).stem + "_ocr.html",
                html_bytes
            )
            status.update(label="✅ Hoàn thành!", state="complete")
        except Exception as e:
            status.update(label=f"❌ Lỗi: {e}", state="error")

if st.session_state.ocr_html_result:
    fname, html_bytes = st.session_state.ocr_html_result
    st.sidebar.download_button(
        label=f"⬇️ Tải xuống {fname}",
        data=html_bytes,
        file_name=fname,
        mime="text/html",
    )

# --- Sidebar: Export ---
st.sidebar.header("📦 Export Dataset")
export_format = st.sidebar.selectbox(
    "Export Format",
    ["PaddleOCR Recognition", "PaddleOCR Detection", "Both"]
)

if st.sidebar.button("📤 Export Dataset"):
    if st.session_state.page_labels:
        from collections import defaultdict
        projects = defaultdict(list)
        for label in st.session_state.page_labels:
            project_name = Path(label.pdf_path).stem
            projects[project_name].append(label)
        
        total_rec = 0
        total_det = 0
        
        for project_name, labels in projects.items():
            project_dir = Path(output_folder) / project_name
            exporter = DatasetExporter(str(project_dir))
            
            # Copy images
            exporter.copy_images_to_export(labels)
            
            if export_format in ["PaddleOCR Recognition", "Both"]:
                _, count = exporter.export_recognition(labels)
                total_rec += count
            
            if export_format in ["PaddleOCR Detection", "Both"]:
                _, count = exporter.export_detection(labels)
                total_det += count
        
        st.sidebar.success(f"✅ Exported: {total_rec} rec, {total_det} det samples")
    else:
        st.sidebar.warning("⚠️ Chưa có labels để export")

# --- Main Content ---
st.title("📝 PDF OCR Labeling Tool")

if st.session_state.page_labels:
    labels = st.session_state.page_labels
    
    # Page navigation
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    with col1:
        if st.button("⬅️ Prev Page"):
            if st.session_state.current_page > 0:
                st.session_state.current_page -= 1
                st.session_state.selected_item = 0  # Reset item selection
                st.rerun()
    with col2:
        page_num = st.number_input(
            "Page", 
            min_value=1, 
            max_value=len(labels),
            value=st.session_state.current_page + 1,
            key="page_jump",
            label_visibility="collapsed"
        )
        if page_num != st.session_state.current_page + 1:
            st.session_state.current_page = page_num - 1
            st.session_state.selected_item = 0
            st.rerun()
    with col3:
        st.write(f"/ {len(labels)} pages")
    with col4:
        if st.button("Next Page ➡️"):
            if st.session_state.current_page < len(labels) - 1:
                st.session_state.current_page += 1
                st.session_state.selected_item = 0
                st.rerun()
    
    # Current page
    current_label = labels[st.session_state.current_page]
    
    # Two columns layout
    col_img, col_detail = st.columns([1, 1])
    
    with col_img:
        st.subheader("🖼️ Page Image")
        
        # Feature 6 & 7: Add Item and AI Reprocess buttons
        col_add, col_reprocess = st.columns(2)
        with col_add:
            if st.button("➕ Add Item", key="add_item_btn", help="Thêm text line mới"):
                # Create new item with next ID
                new_id = len(current_label.items)
                lines_dir = Path(current_label.page_image_path).parent / "lines"
                lines_dir.mkdir(parents=True, exist_ok=True)
                
                new_item = OCRLabelItem(
                    item_id=f"{current_label.page_id}_item_{new_id}",
                    page_id=current_label.page_id,
                    bbox=[[0, 0], [100, 0], [100, 30], [0, 30]],  # Default small bbox
                    ocr_text="",  # Empty for new items
                    ground_truth="",
                    confidence=1.0,
                    line_image_path=str(lines_dir / f"line_{new_id:03d}.png"),
                    is_edited=False
                )
                current_label.items.append(new_item)
                st.session_state.selected_item = len(current_label.items) - 1
                st.session_state['auto_edit_mode'] = True  # Auto enable edit mode on next render
                # Save
                project_dir = Path(output_folder) / Path(current_label.pdf_path).stem
                storage = LabelStorage(str(project_dir))
                storage.save_page_label(current_label)
                st.success("✅ Item mới đã thêm! Bật Edit Mode để vẽ polygon.")
                st.rerun()
        
        with col_reprocess:
            if st.button("🤖 AI Reprocess", key="reprocess_btn", help="Chạy lại OCR cho page này"):
                with st.spinner("Đang chạy OCR..."):
                    try:
                        labeler = OCRLabeler()
                        # Re-process the page with all required arguments
                        project_dir = Path(output_folder) / Path(current_label.pdf_path).stem
                        new_label = labeler.process_page(
                            current_label.page_image_path,
                            current_label.pdf_path,  # Add pdf_path
                            current_label.page_id,
                            str(project_dir)  # output_dir (not lines subfolder)
                        )
                        new_label.pdf_path = current_label.pdf_path
                        
                        # Replace current label
                        st.session_state.page_labels[st.session_state.current_page] = new_label
                        
                        # Save
                        storage = LabelStorage(str(project_dir))
                        storage.save_page_label(new_label)
                        
                        st.session_state.selected_item = 0
                        st.success(f"✅ Đã reprocess! Tìm thấy {len(new_label.items)} items")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Lỗi reprocess: {e}")
        
        if current_label.items:
            # Helper function to check if item needs review
            def needs_review(item):
                return item.ocr_text.strip() != item.ground_truth.strip() and not item.is_edited
            
            # Filter for items needing review
            show_needs_review = st.checkbox("🔴 Show only items needing review", value=False, key="needs_review_cb")
            
            # Get filtered items
            if show_needs_review:
                review_indices = [i for i, item in enumerate(current_label.items) if needs_review(item)]
                if not review_indices:
                    st.success("✅ All items have been reviewed!")
                    show_needs_review = False
            
            # Item navigation with prev/next buttons
            col_prev_item, col_select, col_next_item = st.columns([1, 6, 1])
            
            # Ensure selected_item is valid
            curr_sel = st.session_state.get('selected_item', 0)
            if curr_sel >= len(current_label.items):
                st.session_state['selected_item'] = 0
            
            with col_prev_item:
                if st.button("⬅️", key="prev_item", help="Previous item"):
                    curr = st.session_state.get('selected_item', 0)
                    if curr > 0:
                        st.session_state['selected_item'] = curr - 1
                        st.rerun()
            
            # Format function with review indicator
            def format_item(x):
                item = current_label.items[x]
                indicator = "🔴" if needs_review(item) else "✅"
                return f"{indicator} #{x}: {item.ocr_text[:35]}..."
            
            with col_select:
                # Safe access to selected_item
                current_selected = st.session_state.get('selected_item', 0)
                if current_selected >= len(current_label.items):
                    current_selected = 0
                    
                selected_item = st.selectbox(
                    "Chọn item",
                    range(len(current_label.items)),
                    index=current_selected,
                    format_func=format_item,
                    label_visibility="collapsed"
                )
                st.session_state['selected_item'] = selected_item
            
            with col_next_item:
                if st.button("➡️", key="next_item", help="Next item"):
                    curr = st.session_state.get('selected_item', 0)
                    if curr < len(current_label.items) - 1:
                        st.session_state['selected_item'] = curr + 1
                        st.rerun()
            
            # Toggle buttons
            col_toggle1, col_toggle2, col_toggle3 = st.columns(3)
            with col_toggle1:
                show_overlay = st.checkbox("🔍 Show BBox", value=True, key="show_overlay_cb")
            with col_toggle2:
                show_text = st.checkbox("📝 Show OCR Text", value=True, key="show_text_cb")
            with col_toggle3:
                # Get default value from session state (set by Add Item)
                default_edit = st.session_state.get('auto_edit_mode', False)
                edit_mode = st.checkbox("✏️ Edit Mode", value=default_edit, key="edit_mode_cb")
                # Clear auto_edit_mode after using
                if 'auto_edit_mode' in st.session_state:
                    del st.session_state['auto_edit_mode']
            
            # Get base image
            base_img = draw_bbox_on_image(
                current_label.page_image_path, 
                current_label.items,
                st.session_state.selected_item,
                show_overlay=show_overlay,
                show_text=show_text
            )
            
            if edit_mode:
                item = current_label.items[selected_item]
                
                st.write("**✏️ Vẽ polygon mới trên ảnh:**")
                st.caption("Draw → Vẽ 4 điểm → Auto Confirm → Copy JSON → Paste → Apply | Ctrl+Z: Undo")
                
                # Use custom canvas with zoom/pan
                canvas_editor(
                    image=base_img,
                    existing_polygon=item.bbox,
                    width=700,
                    height=500,
                    key=f"custom_canvas_{st.session_state.get('current_page', 0)}_{selected_item}"
                )
                
                # Paste polygon from canvas
                polygon_input = st.text_input(
                    "📋 Paste JSON từ canvas:",
                    key="polygon_paste_input",
                    placeholder="[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]"
                )
                
                col_apply, col_clear = st.columns(2)
                with col_apply:
                    if st.button("✅ Apply", key="apply_polygon_btn"):
                        if polygon_input:
                            try:
                                new_poly = json.loads(polygon_input)
                                if isinstance(new_poly, list) and len(new_poly) >= 3:
                                    st.session_state['new_drawn_polygon'] = new_poly
                                    st.success(f"✅ Applied {len(new_poly)} điểm!")
                                    st.rerun()
                                else:
                                    st.error("Cần ít nhất 3 điểm")
                            except json.JSONDecodeError:
                                st.error("JSON không hợp lệ")
                        else:
                            st.warning("Paste JSON trước")
                
                with col_clear:
                    if st.button("🔄 Clear", key="clear_polygon_btn"):
                        st.session_state['new_drawn_polygon'] = None
                        st.rerun()
                
                # Show current polygon status
                if st.session_state.get('new_drawn_polygon'):
                    st.info(f"📐 Polygon chờ lưu: {len(st.session_state['new_drawn_polygon'])} điểm")
            else:
                # Only show static image when NOT in edit mode (canvas already shows image)
                st.image(base_img, use_column_width=True)
        else:
            st.warning("Không có items trên page này")
    
    with col_detail:
        st.subheader("📋 Item Details")
        
        if current_label.items:
            item = current_label.items[selected_item]
            
            # Line image
            st.write("**Line Image:**")
            if Path(item.line_image_path).exists():
                st.image(item.line_image_path)
            else:
                st.warning("Line image không tồn tại")
            
            # Info
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.write(f"**Item ID:** {item.item_id}")
                st.write(f"**Page ID:** {item.page_id}")
            with col_info2:
                st.write(f"**Confidence:** {item.confidence:.2%}")
                st.write(f"**Edited:** {'✅' if item.is_edited else '❌'}")
            
            # Polygon bbox editing
            st.write("**Polygon Bbox (editable):**")
            
            # Use canvas polygon if available, otherwise use item bbox
            if st.session_state.get('new_drawn_polygon'):
                polygon = st.session_state['new_drawn_polygon']
                st.success("✏️ Polygon mới từ canvas - bấm Save để lưu!")
            else:
                polygon = item.bbox
            
            # Display 4 points with editable inputs
            new_polygon = []
            cols = st.columns(4)
            point_labels = ["TL", "TR", "BR", "BL"]  # Top-Left, Top-Right, Bottom-Right, Bottom-Left
            
            for j, (col, label) in enumerate(zip(cols, point_labels)):
                with col:
                    if j < len(polygon):
                        x_val = st.number_input(
                            f"{label} X", 
                            value=float(polygon[j][0]),
                            key=f"bbox_{st.session_state.current_page}_{st.session_state.selected_item}_{j}_x",
                            step=1.0
                        )
                        y_val = st.number_input(
                            f"{label} Y", 
                            value=float(polygon[j][1]),
                            key=f"bbox_{st.session_state.current_page}_{st.session_state.selected_item}_{j}_y",
                            step=1.0
                        )
                        new_polygon.append([x_val, y_val])
            
            # OCR Text (readonly)
            st.text_area("OCR Text (PaddleOCR)", item.ocr_text, disabled=True, height=80)
            
            # Ground Truth (editable)
            new_gt = st.text_area(
                "Ground Truth (có thể chỉnh sửa)", 
                item.ground_truth, 
                height=80,
                key=f"gt_{st.session_state.current_page}_{st.session_state.selected_item}"
            )
            
            # Save button
            col_save1, col_save2 = st.columns(2)
            with col_save1:
                # Debug: show current polygon source
                if st.session_state.get('new_drawn_polygon'):
                    st.info(f"📝 Polygon từ canvas: {len(st.session_state['new_drawn_polygon'])} điểm")
                
                if st.button("💾 Save This Item"):
                    changed = False
                    bbox_changed = False
                    final_polygon = None
                    
                    # Check ground_truth change
                    if new_gt != item.ground_truth:
                        current_label.items[st.session_state.selected_item].ground_truth = new_gt
                        changed = True
                    
                    # Priority 1: Check canvas polygon (new_drawn_polygon) - always apply if exists
                    canvas_polygon = st.session_state.get('new_drawn_polygon')
                    if canvas_polygon and len(canvas_polygon) >= 3:
                        current_label.items[st.session_state.selected_item].bbox = canvas_polygon
                        final_polygon = canvas_polygon
                        bbox_changed = True
                        changed = True
                        st.session_state['new_drawn_polygon'] = None  # Clear after use
                    
                    # Priority 2: Check number input polygon if no canvas polygon
                    if not bbox_changed and new_polygon and len(new_polygon) >= 4:
                        new_bbox_int = [[int(p[0]), int(p[1])] for p in new_polygon]
                        orig_bbox_int = [[int(p[0]), int(p[1])] for p in item.bbox] if item.bbox else []
                        if new_bbox_int != orig_bbox_int:
                            current_label.items[st.session_state.selected_item].bbox = new_polygon
                            final_polygon = new_polygon
                            bbox_changed = True
                            changed = True
                    
                    # Re-crop line image if bbox changed - use polygon crop for accuracy
                    if bbox_changed and final_polygon:
                        try:
                            if len(final_polygon) == 4:
                                # Use perspective transform for 4-point polygon
                                crop_polygon_image(current_label.page_image_path, final_polygon, item.line_image_path)
                            else:
                                # Fallback to bounding rect for other polygons
                                xs = [p[0] for p in final_polygon]
                                ys = [p[1] for p in final_polygon]
                                rect_bbox = [min(xs), min(ys), max(xs), max(ys)]
                                crop_line_image(current_label.page_image_path, rect_bbox, item.line_image_path)
                            st.info("📷 Line image updated!")
                        except Exception as e:
                            st.error(f"Lỗi crop image: {e}")
                    
                    if changed:
                        current_label.items[st.session_state.selected_item].is_edited = True
                        # Save to file
                        project_dir = Path(output_folder) / Path(current_label.pdf_path).stem
                        storage = LabelStorage(str(project_dir))
                        storage.save_page_label(current_label)
                        # Clear localStorage after successful save
                        st_javascript("localStorage.removeItem('streamlit_canvas_polygon');")
                        st.session_state['last_polygon_timestamp'] = 0
                        st.success("✅ Saved!")
                        st.rerun()
                    else:
                        st.warning("⚠️ Không có thay đổi. Vẽ polygon mới trong canvas và bấm 'Confirm Polygon', hoặc chỉnh sửa Ground Truth.")
            
            with col_save2:
                if st.button("📋 Copy OCR → Ground Truth"):
                    current_label.items[st.session_state.selected_item].ground_truth = item.ocr_text
                    current_label.items[st.session_state.selected_item].is_edited = True
                    st.rerun()

else:
    st.info("👆 Upload PDF files và nhấn 'Process PDFs' để bắt đầu, hoặc nhấn 'Load Existing Labels' để load labels đã có")

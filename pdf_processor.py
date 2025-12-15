import fitz  # PyMuPDF
from pathlib import Path
from typing import List
from PIL import Image

def pdf_to_images(pdf_path: str, output_dir: str, dpi: int = 150) -> List[str]:
    """Chuyển PDF thành ảnh, trả về list path ảnh"""
    doc = fitz.open(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_paths = []
    for page_num, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        img_path = output_dir / f"page_{page_num:04d}.png"
        pix.save(str(img_path))
        image_paths.append(str(img_path))
    
    doc.close()
    return image_paths

def get_text_at_bbox(pdf_path: str, page_num: int, 
                     bbox, 
                     img_width: int, img_height: int) -> str:
    """
    Lấy text từ PDF tại vị trí bbox (scale về tọa độ PDF).
    bbox can be:
      - [x1, y1, x2, y2] bounding rectangle
      - [[x1,y1], [x2,y2], ...] polygon points
    """
    doc = fitz.open(pdf_path)
    page = doc[page_num]
    
    # Scale bbox từ image coords về PDF coords
    pdf_rect = page.rect
    scale_x = pdf_rect.width / img_width
    scale_y = pdf_rect.height / img_height
    
    # Handle both formats: [x1,y1,x2,y2] or [[x1,y1], [x2,y2], ...]
    if isinstance(bbox[0], (list, tuple)):
        # Polygon format - convert to bounding rect
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    else:
        # Already bounding rect format
        x1, y1, x2, y2 = bbox
    
    pdf_bbox = fitz.Rect(
        x1 * scale_x, y1 * scale_y,
        x2 * scale_x, y2 * scale_y
    )
    
    text = page.get_text("text", clip=pdf_bbox).strip()
    doc.close()
    return text

def crop_line_image(image_path: str, bbox: List[float], 
                    output_path: str, padding: int = 5):
    """Crop ảnh line từ ảnh page (dùng bounding rectangle)"""
    img = Image.open(image_path)
    x1, y1, x2, y2 = bbox
    
    # Add padding
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(img.width, x2 + padding)
    y2 = min(img.height, y2 + padding)
    
    cropped = img.crop((x1, y1, x2, y2))
    cropped.save(output_path)
    return output_path


def crop_polygon_image(image_path: str, polygon: List[List[float]], 
                       output_path: str, padding: int = 5):
    """
    Crop ảnh theo polygon 4 điểm, dùng perspective transform.
    Kết quả là ảnh được "duỗi thẳng" theo polygon, tránh overlap.
    
    Args:
        image_path: Đường dẫn ảnh gốc
        polygon: 4 điểm [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 
                 theo thứ tự: top-left, top-right, bottom-right, bottom-left
        output_path: Đường dẫn lưu ảnh crop
        padding: Padding pixels
    """
    import cv2
    import numpy as np
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        # Fallback to bounding rect
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        return crop_line_image(image_path, [min(xs), min(ys), max(xs), max(ys)], output_path, padding)
    
    # Convert polygon to numpy array
    pts = np.array(polygon, dtype=np.float32)
    
    # Sort points: top-left, top-right, bottom-right, bottom-left
    # Calculate center
    center = pts.mean(axis=0)
    
    # Sort by angle from center
    def angle_from_center(pt):
        return np.arctan2(pt[1] - center[1], pt[0] - center[0])
    
    sorted_pts = sorted(pts, key=angle_from_center)
    
    # Reorder: find top-left (smallest sum), then go clockwise
    sums = [p[0] + p[1] for p in sorted_pts]
    tl_idx = sums.index(min(sums))
    ordered_pts = sorted_pts[tl_idx:] + sorted_pts[:tl_idx]
    
    # Ensure clockwise order (top-left, top-right, bottom-right, bottom-left)
    pts_ordered = np.array(ordered_pts, dtype=np.float32)
    
    # Calculate output dimensions
    width1 = np.linalg.norm(pts_ordered[0] - pts_ordered[1])
    width2 = np.linalg.norm(pts_ordered[3] - pts_ordered[2])
    width = int(max(width1, width2)) + 2 * padding
    
    height1 = np.linalg.norm(pts_ordered[0] - pts_ordered[3])
    height2 = np.linalg.norm(pts_ordered[1] - pts_ordered[2])
    height = int(max(height1, height2)) + 2 * padding
    
    # Ensure minimum size
    width = max(width, 10)
    height = max(height, 10)
    
    # Destination points (rectangular)
    dst_pts = np.array([
        [padding, padding],
        [width - padding, padding],
        [width - padding, height - padding],
        [padding, height - padding]
    ], dtype=np.float32)
    
    # Perspective transform
    M = cv2.getPerspectiveTransform(pts_ordered, dst_pts)
    warped = cv2.warpPerspective(img, M, (width, height), 
                                  borderMode=cv2.BORDER_REPLICATE)
    
    # Save
    cv2.imwrite(output_path, warped)
    return output_path


from paddleocr import PaddleOCR
from typing import List
from models import OCRLabelItem, PageLabel
from pdf_processor import crop_line_image, get_text_at_bbox
from pathlib import Path
from PIL import Image
from config import TEXT_OCR_CONFIG
from pdf_processor import crop_polygon_image

import logging
logging.getLogger("ocr_processor").setLevel(logging.ERROR)
logging.basicConfig(level=logging.DEBUG, filename='pdf_labeler.log', format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



class OCRLabeler:
    def __init__(self):
        self.ocr = PaddleOCR(
            **TEXT_OCR_CONFIG
        )
    
    def process_page(self, page_image_path: str, 
                     pdf_path: str,
                     page_id: int,
                     output_dir: str) -> PageLabel:
        """Process một page và trả về PageLabel"""
        
        # OCR
        result = self.ocr.ocr(page_image_path)
        
        # Get image dimensions
        img = Image.open(page_image_path)
        img_width, img_height = img.size
        
        items = []
        lines_dir = Path(output_dir) / "lines"
        lines_dir.mkdir(parents=True, exist_ok=True)
        
        # Parse OCR result - handle both old and new formats
        first_result = result[0] if result else None
        
        if first_result is None:
            return PageLabel(page_id=page_id, page_image_path=page_image_path, 
                           pdf_path=pdf_path, items=[])
        
        # Check format - new format is dict with rec_texts, rec_scores, rec_polys
        if isinstance(first_result, dict):
            rec_texts = first_result.get('rec_texts', [])
            rec_scores = first_result.get('rec_scores', [])
            rec_polys = first_result.get('rec_polys', [])
            
            for item_id in range(len(rec_texts)):
                text = rec_texts[item_id] if item_id < len(rec_texts) else ""
                confidence = float(rec_scores[item_id]) if item_id < len(rec_scores) else 0.0
                
                bbox_points = []
                if item_id < len(rec_polys):
                    poly = rec_polys[item_id]
                    bbox_points = poly.tolist() if hasattr(poly, 'tolist') else list(poly)
                
                if not bbox_points or len(bbox_points) < 4:
                    continue
                
                # Keep polygon format, calculate rect for crop
                polygon = [[float(p[0]), float(p[1])] for p in bbox_points]
                xs = [p[0] for p in polygon]
                ys = [p[1] for p in polygon]
                rect_bbox = [min(xs), min(ys), max(xs), max(ys)]
                
                # Crop line image using rect bounds
                line_img_name = f"page_{page_id:04d}_line_{item_id:04d}.png"
                line_img_path = str(lines_dir / line_img_name)
                crop_polygon_image(page_image_path, polygon, line_img_path)
                
                # Get ground truth from PDF if possible
                ground_truth = get_text_at_bbox(
                    pdf_path, page_id, polygon, img_width, img_height
                )
                
                item = OCRLabelItem(
                    item_id=item_id,
                    page_id=page_id,
                    bbox=polygon,  # Store polygon
                    ocr_text=text,
                    confidence=confidence,
                    ground_truth=ground_truth,
                    line_image_path=line_img_path
                )
                items.append(item)
        else:
            # Old format: list of [bbox, (text, confidence)]
            for item_id, line in enumerate(first_result):
                if not line or len(line) < 2:
                    continue
                    
                bbox_points = line[0]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                text_info = line[1]
                
                # Handle different text_info formats
                if isinstance(text_info, tuple) and len(text_info) >= 2:
                    text, confidence = str(text_info[0]), float(text_info[1])
                elif isinstance(text_info, list) and len(text_info) >= 2:
                    text, confidence = str(text_info[0]), float(text_info[1])
                else:
                    text = str(text_info)
                    confidence = 0.0
                logger.debug(f"OCR Text: {text}, Confidence: {confidence}")
                # Keep polygon format, calculate rect for crop
                polygon = [[float(p[0]), float(p[1])] for p in bbox_points]
                xs = [p[0] for p in polygon]
                ys = [p[1] for p in polygon]
                rect_bbox = [min(xs), min(ys), max(xs), max(ys)]
                
                # Crop line image using rect bounds
                line_img_name = f"page_{page_id:04d}_line_{item_id:04d}.png"
                line_img_path = str(lines_dir / line_img_name)
                crop_polygon_image(page_image_path, polygon, line_img_path)
                
                # Get ground truth from PDF if possible
                ground_truth = get_text_at_bbox(
                    pdf_path, page_id, polygon, img_width, img_height
                )
                
                item = OCRLabelItem(
                    item_id=item_id,
                    page_id=page_id,
                    bbox=polygon,  # Store polygon
                    ocr_text=text,
                    confidence=confidence,
                    ground_truth=ground_truth,
                    line_image_path=line_img_path
                )
                items.append(item)
        
        return PageLabel(
            page_id=page_id,
            page_image_path=page_image_path,
            pdf_path=pdf_path,
            items=items
        )


from dataclasses import dataclass, field, asdict
from typing import List
import json

@dataclass
class OCRLabelItem:
    """Một text line được OCR detect"""
    item_id: int
    page_id: int
    bbox: List[List[float]]     # Polygon: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    ocr_text: str               # Text từ PaddleOCR
    confidence: float
    ground_truth: str = ""      # Text đã sửa (editable)
    line_image_path: str = ""
    is_edited: bool = False     # Flag đánh dấu đã edit

@dataclass  
class PageLabel:
    """Label của một page"""
    page_id: int
    page_image_path: str
    pdf_path: str
    items: List[OCRLabelItem] = field(default_factory=list)
    
    def to_dict(self):
        return {
            "page_id": self.page_id,
            "page_image_path": self.page_image_path,
            "pdf_path": self.pdf_path,
            "items": [asdict(item) for item in self.items]
        }
    
    def save_json(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load_json(cls, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        items = [OCRLabelItem(**item) for item in data['items']]
        return cls(
            page_id=data['page_id'],
            page_image_path=data['page_image_path'],
            pdf_path=data['pdf_path'],
            items=items
        )

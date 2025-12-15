from pathlib import Path
from typing import List, Optional
from models import PageLabel
import json

class LabelStorage:
    """Quản lý lưu/load labels"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.labels_dir = self.output_dir / "labels"
        self.labels_dir.mkdir(parents=True, exist_ok=True)
    
    def get_label_path(self, page_id: int) -> Path:
        return self.labels_dir / f"page_{page_id:04d}.json"
    
    def save_page_label(self, page_label: PageLabel):
        """Lưu label của một page"""
        path = self.get_label_path(page_label.page_id)
        page_label.save_json(str(path))
    
    def load_page_label(self, page_id: int) -> Optional[PageLabel]:
        """Load label của một page"""
        path = self.get_label_path(page_id)
        if path.exists():
            return PageLabel.load_json(str(path))
        return None
    
    def load_all_labels(self) -> List[PageLabel]:
        """Load tất cả labels trong project"""
        labels = []
        for json_file in sorted(self.labels_dir.glob("page_*.json")):
            labels.append(PageLabel.load_json(str(json_file)))
        return labels
    
    def update_ground_truth(self, page_id: int, item_id: int, new_text: str):
        """Cập nhật ground_truth của một item"""
        page_label = self.load_page_label(page_id)
        if page_label:
            for item in page_label.items:
                if item.item_id == item_id:
                    item.ground_truth = new_text
                    item.is_edited = True
                    break
            self.save_page_label(page_label)

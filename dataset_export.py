from pathlib import Path
from typing import List, Tuple
from models import PageLabel
import shutil
import json

class DatasetExporter:
    """Export labels sang format PaddleOCR"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.export_dir = self.output_dir / "export"
        self.export_dir.mkdir(parents=True, exist_ok=True)
    
    def export_recognition(self, labels: List[PageLabel], 
                           output_name: str = "rec_train.txt") -> Tuple[str, int]:
        """
        Export format cho PaddleOCR Recognition:
        image_path\ttext_label
        """
        output_path = self.export_dir / output_name
        lines = []
        
        for page_label in labels:
            for item in page_label.items:
                # Ưu tiên ground_truth nếu đã edit, không thì dùng ocr_text
                text = item.ground_truth if item.ground_truth else item.ocr_text
                if text and item.line_image_path:
                    # Relative path từ export folder
                    line_path = Path(item.line_image_path)
                    if line_path.exists():
                        rel_path = line_path.name  # Just filename
                        lines.append(f"lines/{rel_path}\t{text}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        return str(output_path), len(lines)
    
    def export_detection(self, labels: List[PageLabel],
                         output_name: str = "det_train.txt") -> Tuple[str, int]:
        """
        Export format cho PaddleOCR Detection:
        image_path\t[{"transcription": "text", "points": [[x1,y1],...]}]
        """
        output_path = self.export_dir / output_name
        
        lines = []
        for page_label in labels:
            img_path = Path(page_label.page_image_path)
            if not img_path.exists():
                continue
                
            annotations = []
            for item in page_label.items:
                text = item.ground_truth if item.ground_truth else item.ocr_text
                x1, y1, x2, y2 = item.bbox
                points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                annotations.append({
                    "transcription": text,
                    "points": points
                })
            
            rel_path = f"images/{img_path.name}"
            lines.append(f"{rel_path}\t{json.dumps(annotations, ensure_ascii=False)}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        return str(output_path), len(lines)
    
    def copy_images_to_export(self, labels: List[PageLabel]):
        """Copy ảnh vào folder export để dễ train"""
        images_dir = self.export_dir / "images"
        lines_dir = self.export_dir / "lines"
        images_dir.mkdir(exist_ok=True)
        lines_dir.mkdir(exist_ok=True)
        
        for page_label in labels:
            # Copy page image
            src = Path(page_label.page_image_path)
            if src.exists():
                shutil.copy(src, images_dir / src.name)
            
            # Copy line images
            for item in page_label.items:
                src = Path(item.line_image_path)
                if src.exists():
                    shutil.copy(src, lines_dir / src.name)

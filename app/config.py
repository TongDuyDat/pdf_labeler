"""
Configuration settings for FastAPI OCR Application
"""
import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent

# Model settings
MODEL_LANG = "vi"  # Vietnamese language support
USE_GPU = True  # Set to False for CPU-only mode
DEVICE = "gpu" if USE_GPU else "cpu"

# File upload settings
MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 10MB in bytes
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# CORS settings
CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8000",
]

# OCR Model settings
TEXT_OCR_CONFIG = {
    # Tắt các options có thể ảnh hưởng coordinates
    "use_doc_orientation_classify": False,
    "use_doc_unwarping": False,
    "use_textline_orientation": False,
    "lang": "vi",
    #"text_recognition_model_dir": "/mnt/d/ThucTap/OCR_Labs/models/tdd_ocr",
    "device": "cpu",
}

# Table OCR settings (PPStructureV3)
TABLE_OCR_CONFIG = {
    # "lang": "vi", 
    "device": "cpu",
    #"text_recognition_model_dir": "/mnt/d/ThucTap/OCR_Labs/models/tdd_ocr",
    "use_doc_unwarping": True,            # Làm phẳng tài liệu
    "use_textline_orientation": True, 
    # "doc_parser": True
}

# Output directory
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

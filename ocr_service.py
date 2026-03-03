"""
OCR Service layer with model caching and async processing
"""
import asyncio
import os
from typing import Optional, Dict, Any, List
from paddleocr import PaddleOCR, PPStructureV3
import config
from models import OCRTextResult, BoundingBox
from paddleocr import PaddleOCRVL
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Union
import fitz
import tempfile
# Font path for Vietnamese support - update this path to your font location
VIETNAMESE_FONT_PATH = os.environ.get(
    "VIETNAMESE_FONT_PATH", 
    "/home/tongdat/miniconda3/envs/ppocr310/lib/python3.10/site-packages/cv2/qt/fonts/DejaVuSans.ttf"
)


def save_ocr_result_vietnamese(image_path: str, result, output_dir: str, font_path: str = None):
    """
    Save OCR result to image with Vietnamese font support
    
    Args:
        image_path: Path to original image
        result: OCR result object from PaddleOCR
        output_dir: Output directory to save the result image
        font_path: Path to TTF font file that supports Vietnamese
    """
    if font_path is None:
        font_path = VIETNAMESE_FONT_PATH
    
    # Load image
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Try to load font, fallback to default if not found
    try:
        font = ImageFont.truetype(font_path, 18)
    except Exception as e:
        print(f"⚠️ Could not load font {font_path}: {e}")
        print("⚠️ Using default font (Vietnamese may not display correctly)")
        font = ImageFont.load_default()
    
    # Extract texts and polygons from result
    if isinstance(result, dict):
        rec_texts = result.get('rec_texts', [])
        rec_polys = result.get('rec_polys', [])
    elif hasattr(result, 'rec_texts') and hasattr(result, 'rec_polys'):
        rec_texts = result.rec_texts
        rec_polys = result.rec_polys
    else:
        print("⚠️ Unknown result format, cannot save image")
        return
    
    # Draw each detection
    for i, poly in enumerate(rec_polys):
        # Convert polygon to list of tuples
        if hasattr(poly, 'tolist'):
            poly = poly.tolist()
        points = [(int(p[0]), int(p[1])) for p in poly]
        
        # Draw polygon (bounding box)
        draw.polygon(points, outline='red', width=2)
        
        # Draw text above the polygon
        if i < len(rec_texts):
            text = rec_texts[i]
            # Position text at top-left of polygon
            text_x = min(p[0] for p in points)
            text_y = min(p[1] for p in points) - 20
            
            # Draw text background for better visibility
            bbox = draw.textbbox((text_x, text_y), text, font=font)
            draw.rectangle(bbox, fill='white')
            draw.text((text_x, text_y), text, font=font, fill='blue')
    
    # Save result
    os.makedirs(output_dir, exist_ok=True)
    output_filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, f"ocr_{output_filename}")
    img.save(output_path)
    print(f"✅ Saved OCR result to {output_path}")

class ProtonxModel:
    def __init__(self, path):
        self.model_path = path
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.max_length = 160
    def generate(self, text):
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                num_beams=10,
                num_return_sequences=1,     # <- return all beams
                max_new_tokens=self.max_length,
                early_stopping=True,
                return_dict_in_generate=True,  # <- return full dict
                output_scores=True             # <- include beam scores
            )

        sequences = outputs.sequences
        scores = outputs.sequences_scores

        for i, (seq, score) in enumerate(zip(sequences, scores)):
            decoded = self.tokenizer.decode(seq, skip_special_tokens=True)
            return decoded

    

class OCRModelManager:
    """
    Singleton class to manage PaddleOCR models with caching
    """
    _instance = None
    _text_ocr_model: Optional[PaddleOCR] = None
    _table_ocr_model: Optional[PaddleOCRVL] = None
    _protonx_model: Optional[ProtonxModel] = None
    _protonx_lock = asyncio.Lock()  # Separate lock for text model
    _text_lock = asyncio.Lock()  # Separate lock for text model
    _table_lock = asyncio.Lock()  # Separate lock for table model
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    async def get_text_ocr_model(self) -> PaddleOCR:
        """
        Get or initialize text OCR model (lazy loading with caching)
        
        Returns:
            PaddleOCR instance
        """
        if self._text_ocr_model is None:
            async with self._text_lock:  # Use text-specific lock
                # Double-check locking pattern
                if self._text_ocr_model is None:
                    # Run model initialization in thread pool to avoid blocking
                    loop = asyncio.get_event_loop()
                    self._text_ocr_model = await loop.run_in_executor(
                        None,
                        lambda: PaddleOCR(**config.TEXT_OCR_CONFIG)
                    )
                    print("✅ Text OCR model loaded and cached")
        
        return self._text_ocr_model
    
    async def get_table_ocr_model(self) -> PPStructureV3:
        """
        Get or initialize table OCR model (lazy loading with caching)
        
        Returns:
            PPStructureV3 instance
        """
        if self._table_ocr_model is None:
            async with self._table_lock:  # Use table-specific lock
                # Double-check locking pattern
                if self._table_ocr_model is None:
                    # Run model initialization in thread pool to avoid blocking
                    loop = asyncio.get_event_loop()
                    self._table_ocr_model = await loop.run_in_executor(
                        None,
                        lambda: PPStructureV3(**config.TABLE_OCR_CONFIG)
                    )
                    print("✅ Table OCR model loaded and cached")
        
        return self._table_ocr_model
    
    async def get_protonx_model(self):
        if self._protonx_model is None:
            async with self._protonx_lock:  # Use table-specific lock
                # Double-check locking pattern
                if self._protonx_model is None:
                    # Run model initialization in thread pool to avoid blocking
                    loop = asyncio.get_event_loop()
                    self._protonx_model = await loop.run_in_executor(
                        None,
                        lambda: ProtonxModel(path="/mnt/d/ThucTap/OCR_Labs/models/protonx-legal-tc")
                    )
                    print("✅ Protonx model loaded and cached")
        
        return self._protonx_model
    


# Global instance
model_manager = OCRModelManager()

async def process_text_ocr(image_path: str) -> List[OCRTextResult]:
    """
    Process text OCR on an image
    
    Args:
        image_path: Path to image file
        
    Returns:
        List of OCR text results
    """
    # Get cached model
    ocr_model = await model_manager.get_text_ocr_model()
    fix_model = await model_manager.get_protonx_model()
    # Run OCR in thread pool to avoid blocking event loop
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: ocr_model.ocr(image_path)
    )
    # Parse results
    ocr_results = []
    
    # New PaddleOCR format with custom config returns a list of dicts
    if result and len(result) > 0:
        first_result = result[0]
        # save_ocr_result_vietnamese(image_path, first_result, "output", font_path=VIETNAMESE_FONT_PATH)
        # Check if it's the new format (dict with rec_texts, rec_scores, rec_polys)
        if isinstance(first_result, dict):
            rec_texts = first_result.get('rec_texts', [])
            rec_scores = first_result.get('rec_scores', [])
            rec_polys = first_result.get('rec_polys', [])
            
            # Combine results
            for i in range(len(rec_texts)):
                text = rec_texts[i] if i < len(rec_texts) else ""
                confidence = float(rec_scores[i]) if i < len(rec_scores) else 0.0
                text = fix_model.generate(text)
                first_result['rec_texts'][i] = text
                # Convert polygon to points format [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                bbox_points = []
                if i < len(rec_polys):
                    poly = rec_polys[i]
                    # poly is array([[x1,y1], [x2,y2], [x3,y3], [x4,y4]])
                    bbox_points = poly.tolist() if hasattr(poly, 'tolist') else list(poly)
                
                ocr_results.append(OCRTextResult(
                    text=text,
                    confidence=confidence,
                    bounding_box=BoundingBox(points=bbox_points) if bbox_points else None
                ))
            first_result.save_to_img("output")
        # Old format (list of [bbox, (text, confidence)])
        else:
            for line in first_result:
                if line and len(line) >= 2:
                    bbox_points = line[0]  # Bounding box coordinates
                    text_info = line[1]    # (text, confidence)
                    
                    if text_info and len(text_info) >= 2:
                        text = text_info[0]
                        confidence = float(text_info[1])
                        
                        ocr_results.append(OCRTextResult(
                            text=text,
                            confidence=confidence,
                            bounding_box=BoundingBox(points=bbox_points)
                        ))
    
    return ocr_results


async def process_pdf_ocr(pdf_path: str) -> str:
    """
    Convert each page of a PDF to image, run table OCR, return combined markdown string.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Combined markdown content from all pages
    """
    table_model = await model_manager.get_table_ocr_model()
    loop = asyncio.get_event_loop()

    doc = fitz.open(pdf_path)
    all_markdown: List[str] = []
    tmp_images: List[str] = []

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_img:
                pix.save(tmp_img.name)
                tmp_images.append(tmp_img.name)

            img_path = tmp_images[-1]
            result = await loop.run_in_executor(
                None,
                lambda p=img_path: table_model.predict(p)
            )

            page_parts: List[str] = []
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
        doc.close()
        for tmp in tmp_images:
            try:
                import os
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass

    return "\n\n".join(all_markdown)


async def process_table_ocr(image_path: str, output_format: str = "markdown") -> Dict[str, Any]:
    """
    Process table OCR on an image
    
    Args:
        image_path: Path to image file
        output_format: Output format ("markdown" or "text")
        
    Returns:
        Dictionary with table content and metadata
    """
    # Get cached model
    table_model = await model_manager.get_table_ocr_model()
    
    # Run table OCR in thread pool
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        lambda: table_model.predict(image_path)
    )
    
    # Process results
    content = ""
    raw_result = None
    
    if result:
        # PPStructureV3 returns a list of results
        for res in result:
            raw_result = {
                "layout": getattr(res, 'layout', None),
                "ocr": getattr(res, 'ocr', None),
            }
            
            # Extract content based on format
            if output_format == "markdown":
                # Try to get markdown representation
                try:
                    # # Save to markdown and read it
                    # import tempfile
                    # import os
                    # with tempfile.TemporaryDirectory() as tmp_dir:
                    #     res.save_to_markdown(save_path=tmp_dir)
                    #     # Find the generated markdown file
                    #     md_files = [f for f in os.listdir(tmp_dir) if f.endswith('.md')]
                    #     if md_files:
                    #         with open(os.path.join(tmp_dir, md_files[0]), 'r', encoding='utf-8') as f:
                    #             content = f.read()
                    content = str(res.markdown["markdown_texts"])
                    # res.save_to_json(save_path="./output") ## Save the current image's structured result in JSON format
                    res.save_to_markdown(save_path="./output")
                    
                except Exception as e:
                    # Fallback to text if markdown fails
                    content = str(res)
            else:
                # Plain text format
                content = str(res)
    
    return {
        "format": output_format,
        "content": content,
        "raw_result": raw_result
    }

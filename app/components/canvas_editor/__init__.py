"""
Custom Streamlit component for interactive canvas with zoom/pan/draw polygon.
Uses components.html() for reliable rendering.
"""
import streamlit.components.v1 as components
from pathlib import Path
import base64
from PIL import Image
import io

COMPONENT_DIR = Path(__file__).parent / "frontend"

def _image_to_base64(image):
    """Convert PIL Image to base64 string."""
    if isinstance(image, str):
        with open(image, "rb") as f:
            return base64.b64encode(f.read()).decode()
    elif isinstance(image, Image.Image):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()
    return None

def canvas_editor(image, existing_polygon=None, width=800, height=600, key=None):
    """
    Custom canvas component with zoom/pan/draw polygon.
    Returns None - use copy-paste workflow.
    """
    image_base64 = _image_to_base64(image)
    
    if isinstance(image, str):
        img = Image.open(image)
        img_width, img_height = img.size
    else:
        img_width, img_height = image.size
    
    polygon_json = existing_polygon if existing_polygon else []
    
    html_path = COMPONENT_DIR / "index.html"
    with open(html_path, "r", encoding="utf-8") as f:
        html_template = f.read()
    
    html_content = html_template.replace("{{IMAGE_BASE64}}", image_base64 or "")
    html_content = html_content.replace("{{IMAGE_WIDTH}}", str(img_width))
    html_content = html_content.replace("{{IMAGE_HEIGHT}}", str(img_height))
    html_content = html_content.replace("{{CANVAS_WIDTH}}", str(width))
    html_content = html_content.replace("{{CANVAS_HEIGHT}}", str(height))
    html_content = html_content.replace("{{EXISTING_POLYGON}}", str(polygon_json))
    
    components.html(html_content, height=height + 180, scrolling=False)
    return None

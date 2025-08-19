from PIL import Image
import pytesseract
import io
import torch
from transformers import CLIPProcessor, CLIPModel
import os
import docx
from bs4 import BeautifulSoup
from pypdf import PdfReader
import json

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
_clip_model = None
_clip_processor = None

def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return _clip_model, _clip_processor

def extract_text_and_images(file_path):
    ext = file_path.lower().split('.')[-1]
    text = ""
    images = []
    if ext == "pdf":
        reader = PdfReader(file_path)
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        for page in reader.pages:
            if '/XObject' in page.get('/Resources', {}):
                xObject = page['/Resources']['/XObject'].get_object()
                for obj in xObject:
                    if xObject[obj]['/Subtype'] == '/Image':
                        data = xObject[obj]._data
                        try:
                            img = Image.open(io.BytesIO(data))
                            images.append(img)
                        except Exception:
                            pass
    elif ext in ["docx", "doc"]:
        doc = docx.Document(file_path)
        text = " ".join(p.text for p in doc.paragraphs)
        for rel in doc.part.rels.values():
            if "image" in rel.target_ref:
                try:
                    img_bytes = rel.target_part.blob
                    img = Image.open(io.BytesIO(img_bytes))
                    images.append(img)
                except Exception:
                    pass
    elif ext in ["html", "htm"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f, "html.parser")
            text = soup.get_text()
            for img_tag in soup.find_all('img'):
                src = img_tag.get('src')
                if src and os.path.exists(src):
                    try:
                        img = Image.open(src)
                        images.append(img)
                    except Exception:
                        pass
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text.strip(), images

def process_images_and_store(conn, doc_id, filename, images):
    clip_model, clip_processor = get_clip()
    import tempfile, os
    from tidb_embed_ingest import upload_to_cloudinary
    with conn.cursor() as cur:
        for j, img in enumerate(images):
            ocr_text = pytesseract.image_to_string(img)
            inputs = clip_processor(images=img, return_tensors="pt")
            with torch.no_grad():
                img_vec = clip_model.get_image_features(**inputs)[0].cpu().numpy().tolist()
            # Save image temporarily and upload to Cloudinary
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                img.save(tmp.name)
                image_url = upload_to_cloudinary(tmp.name, public_id=f"{doc_id}/img_{j}")
            cur.execute(
                "INSERT INTO embeddings (id, filename, chunk_index, chunk, vector, image_url) VALUES (%s, %s, %s, %s, %s, %s)",
                (doc_id, filename, f"img_{j}", ocr_text, json.dumps(img_vec), image_url)
            )
            try:
                os.remove(tmp.name)
            except Exception:
                pass

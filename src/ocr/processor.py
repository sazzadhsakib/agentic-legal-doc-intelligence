import cv2
import easyocr
import numpy as np
import json
import fitz  # PyMuPDF
import time
from pdf2image import convert_from_path
from pydantic import BaseModel
from typing import Dict, Any, Tuple
from openai import OpenAI
from src.config import settings

# Always return a stable schema
DEFAULT_SCHEMA = {
    "parties": [], "dates": [], "deadlines": [],
    "monetary_values": [], "organizations": [],
    "document_type": [], "obligations": []
}

class ExtractedDocument(BaseModel):
    raw_text: str
    structured_data: Dict[str, Any]
    metadata: Dict[str, Any]  # Observability additions

class DocumentProcessor:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
        self.client = OpenAI(api_key=settings.openai_api_key)

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=30)
        _, thresh = cv2.threshold(denoised, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def process_pdf(self, file_path: str) -> ExtractedDocument:
        start_time = time.time()
        raw_text = ""
        extraction_method = "native"
        ocr_confidence = 1.0

        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    raw_text += page.get_text()
        except Exception as e:
            print(f"Native extraction failed, falling back to OCR: {e}")

        # Fallback to OCR if native text is too sparse
        if len(raw_text.strip()) < 150:
            extraction_method = "ocr"
            raw_text, ocr_confidence = self._perform_ocr(file_path)

        structured_data = self.extract_structured_data(raw_text)

        return ExtractedDocument(
            raw_text=raw_text,
            structured_data=structured_data,
            metadata={
                "extraction_method": extraction_method,
                "ocr_confidence": round(ocr_confidence, 2),
                "processing_time_sec": round(time.time() - start_time, 2),
                "char_count": len(raw_text)
            }
        )

    def _perform_ocr(self, file_path: str) -> Tuple[str, float]:
        images = convert_from_path(file_path)
        full_text_pages = []
        confidences = []

        try:
            for img in images:
                cv_img = np.array(img)
                processed_img = self.preprocess_image(cv_img)
                results = self.reader.readtext(processed_img)

                for res in results:
                    if res[2] > 0.35:  # Confidence filtering
                        full_text_pages.append(res[1])
                        confidences.append(res[2])
        except Exception as e:
            print(f"OCR Critical Failure: {e}")
            return "", 0.0

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
        return " ".join(full_text_pages), avg_conf

    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        if not text.strip():
            return DEFAULT_SCHEMA

        if settings.openai_api_key == "mock_key_for_testing":
            mock_data = DEFAULT_SCHEMA.copy()
            mock_data["document_type"] = ["Mock Legal File"]
            return mock_data

        system_prompt = (
            "Extract entities from this legal document text. Output valid JSON strictly matching these keys: "
            "'parties', 'dates', 'deadlines', 'monetary_values', 'organizations', 'document_type', 'obligations'. "
            "All keys must map to arrays of strings. If none found, return an empty array."
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Text:\n\n{text[:4000]}"}
                ],
                temperature=0.1
            )
            data = json.loads(response.choices[0].message.content or "{}")
            # Ensure stable schema even if LLM misses a key
            return {k: data.get(k, []) for k in DEFAULT_SCHEMA.keys()}
        except Exception as e:
            print(f"LLM Extraction Error: {e}")
            return DEFAULT_SCHEMA
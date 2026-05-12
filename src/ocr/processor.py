import cv2
import easyocr
import numpy as np
import json
from pdf2image import convert_from_path
from pydantic import BaseModel
from typing import Dict, Any
from openai import OpenAI
from src.config import settings

class ExtractedDocument(BaseModel):
    raw_text: str
    structured_data: Dict[str, Any]

class DocumentProcessor:
    def __init__(self):
        self.reader = easyocr.Reader(['en'])
        self.client = OpenAI(api_key=settings.openai_api_key)

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(gray, h=30)
        _, thresh = cv2.threshold(denoised, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def extract_structured_data(self, text: str) -> Dict[str, Any]:
        if settings.openai_api_key == "mock_key_for_testing":
            return {
                "dates": ["Mock Date 2026"],
                "monetary_values": [],
                "emails": ["mock@example.com"],
                "organizations": ["Mock Corp"]
            }

        system_prompt = (
            "You are an expert data extraction assistant. "
            "Extract the following entities from the provided messy OCR text: "
            "dates, monetary_values, emails, and organizations. "
            "Correct obvious OCR typos in the extracted entities (e.g., 'talha@ideabuilders. studio' -> 'talha@ideabuilders.studio'). "
            "Output strictly as a JSON object with keys: 'dates', 'monetary_values', 'emails', 'organizations'. "
            "Each key should map to a list of strings."
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Extract entities from this text:\n\n{text}"}
                ],
                temperature=0.1
            )
            # OpenAI guarantees JSON format when response_format is set
            return json.loads(response.choices[0].message.content or "{}")
        except Exception as e:
            print(f"Extraction error: {e}")
            return {"dates": [], "monetary_values": [], "emails": [], "organizations": []}

    def process_pdf(self, file_path: str) -> ExtractedDocument:
        images = convert_from_path(file_path)
        full_text_pages = []

        for img in images:
            cv_img = np.array(img)
            processed_img = self.preprocess_image(cv_img)
            results = self.reader.readtext(processed_img)
            text = " ".join([res[1] for res in results])
            full_text_pages.append(text)

        combined_text = "\n".join(full_text_pages)
        structured_data = self.extract_structured_data(combined_text)

        return ExtractedDocument(
            raw_text=combined_text,
            structured_data=structured_data
        )
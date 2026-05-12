from pydantic import BaseModel
from typing import List, Dict, Any
from openai import OpenAI
from src.feedback.loop import FeedbackLoop
from src.config import settings

class DraftResult(BaseModel):
    content: str
    sources_used: List[str]

class DraftGenerator:
    def __init__(self):
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = "gpt-4o-mini"
        self.feedback = FeedbackLoop()

    def generate_summary(self, query: str, structured_data: Dict[str, Any], evidence: List[Dict[str, Any]]) -> DraftResult:
        context_text = ""
        source_ids = []
        for i, ev in enumerate(evidence):
            chunk_text = ev.get("text", "")
            chunk_id = ev.get("id", f"chunk_{i}")
            context_text += f"\n--- Evidence [{chunk_id}] ---\n{chunk_text}\n"
            source_ids.append(chunk_id)

        active_rules = self.feedback.get_active_rules()

        system_prompt = (
            "You are an expert legal AI assistant. Draft a response based STRICTLY on the provided evidence.\n"
            "DO NOT invent facts. If the answer is not in the evidence, state 'Insufficient information in source documents.'\n"
            f"{active_rules}"
        )

        user_prompt = f"""
        Task/Query: {query}
        Extracted Entities: {structured_data}
        Source Evidence: {context_text}
        """

        if settings.openai_api_key == "mock_key_for_testing":
            return DraftResult(
                content=f"[MOCK DRAFT] Applied Rules: {bool(active_rules)}. Content based on {len(evidence)} evidence chunks...",
                sources_used=source_ids
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )

        return DraftResult(
            content=response.choices[0].message.content or "No content generated.",
            sources_used=source_ids
        )
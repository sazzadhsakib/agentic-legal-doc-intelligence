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

    def generate_summary(
        self,
        query: str,
        structured_data: Dict[str, Any],
        evidence: List[Dict[str, Any]],
    ) -> DraftResult:
        context_text = ""
        source_ids = []

        for ev in evidence:
            chunk_id = ev.get("id")
            chunk_text = ev.get("text", "")
            context_text += f"\n[SOURCE_ID: {chunk_id}]\n{chunk_text}\n"
            source_ids.append(chunk_id)

        active_rules = self.feedback.get_active_rules()
        allowed_ids_str = ", ".join(source_ids)

        system_prompt = (
            "You are an expert legal AI. Generate a professional draft based STRICTLY on the provided Source Evidence.\n"
            "MANDATORY STRUCTURE:\n"
            "1. Executive Summary\n"
            "2. Key Findings\n"
            "3. Deadlines\n"
            "4. Risks or Missing Information\n\n"
            "CRITICAL GROUNDING RULE: Every factual claim MUST end with an inline citation.\n"
            f"ALLOWED SOURCE IDs: {allowed_ids_str}\n"
            "Do NOT invent Source IDs. Format citations as: [Source: doc_id_chunk_1].\n"
            "If information is missing, state 'Insufficient information in source documents.'\n"
            f"{active_rules}"
        )

        user_prompt = f"Query: {query}\n\nExtracted Entities: {structured_data}\n\nSource Evidence:\n{context_text}"

        if settings.openai_api_key == "mock_key_for_testing":
            return DraftResult(
                content=f"### Executive Summary\nMock summary [Source: {source_ids[0] if source_ids else 'none'}].",
                sources_used=source_ids,
            )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
            )
            content = response.choices[0].message.content or "Generation failed."
        except Exception as e:
            print(f"Generation error: {e}")
            content = "Error generating draft."

        return DraftResult(content=content, sources_used=source_ids)

import os
from pydantic import BaseModel
from typing import List, Dict, Any
from openai import OpenAI

class DraftResult(BaseModel):
    content: str
    sources_used: List[str]

class DraftGenerator:
    def __init__(self):
        # Assumes OPENAI_API_KEY is set in your environment variables
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "mock_key_for_testing"))
        self.model = "gpt-4o-mini" # Fast, cost-effective for structured tasks

    def generate_summary(self, query: str, structured_data: Dict[str, Any], evidence: List[Dict[str, Any]]) -> DraftResult:
        # 1. Format the evidence to be inspectable
        context_text = ""
        source_ids = []
        for i, ev in enumerate(evidence):
            chunk_text = ev.get("text", "")
            chunk_id = ev.get("id", f"chunk_{i}")
            context_text += f"\n--- Evidence [{chunk_id}] ---\n{chunk_text}\n"
            source_ids.append(chunk_id)

        # 2. Construct the grounded prompt
        system_prompt = (
            "You are an expert legal AI assistant. Your task is to draft a Case Fact Summary or relevant legal response based STRICTLY on the provided evidence.\n"
            "DO NOT invent facts. If the answer is not in the evidence, state 'Insufficient information in source documents.'\n"
            "Use formal, clear, and professional language."
        )

        user_prompt = f"""
        Task/Query: {query}

        Extracted Entities:
        {structured_data}

        Source Evidence:
        {context_text}

        Please generate the draft.
        """

        # Mock response for testing if no API key is provided
        if self.client.api_key == "mock_key_for_testing":
            return DraftResult(
                content=f"[MOCK DRAFT] Based on the entities {list(structured_data.keys())} and the {len(evidence)} pieces of evidence, here is your generated legal summary...",
                sources_used=source_ids
            )

        # 3. Call the LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2 # Low temperature for factual consistency
        )

        return DraftResult(
            content=response.choices[0].message.content,
            sources_used=source_ids
        )
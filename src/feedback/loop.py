import json
import os
from pydantic import BaseModel
from typing import List
from openai import OpenAI
from src.config import settings


class EditRecord(BaseModel):
    doc_id: str
    original_draft: str
    edited_draft: str


class FeedbackLoop:
    def __init__(self, rules_file: str = "data/learned_rules.json"):
        self.rules_file = rules_file
        self.learned_rules: List[str] = self._load_rules()
        self.client = OpenAI(api_key=settings.openai_api_key)

    def _load_rules(self) -> List[str]:
        if not os.path.exists(self.rules_file):
            return []
        try:
            with open(self.rules_file, "r") as f:
                return json.load(f)
        except:
            return []

    def _save_rules(self) -> None:
        os.makedirs(os.path.dirname(self.rules_file), exist_ok=True)
        with open(self.rules_file, "w") as f:
            json.dump(self.learned_rules[-5:], f, indent=2)

    def process_edit(self, record: EditRecord) -> str:
        if settings.openai_api_key == "mock_key_for_testing":
            return "Mock: Edited tracked, rule engine disabled."

        prompt = (
            "Compare the ORIGINAL and EDITED legal drafts. Extract exactly ONE formatting, stylistic, "
            "or structural rule applied by the human.\n"
            "Constraints:\n"
            "1. Must be generalized (no document-specific facts).\n"
            "2. Must be concise (under 15 words).\n"
            "3. If no clear rule was added, reply with: NONE.\n\n"
            f"ORIGINAL:\n{record.original_draft}\n\nEDITED:\n{record.edited_draft}"
        )

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            extracted_rule = response.choices[0].message.content.strip()

            if extracted_rule.upper() != "NONE":
                # Normalize and deduplicate
                clean_rule = extracted_rule.replace('"', "").strip()
                if clean_rule not in self.learned_rules:
                    self.learned_rules.append(clean_rule)
                    self._save_rules()
                    return f"Learned new rule: {clean_rule}"

        except Exception as e:
            return f"Rule extraction failed: {e}"

        return "Edit logged; no new reusable structural pattern identified."

    def get_active_rules(self) -> str:
        if not self.learned_rules:
            return ""
        return "\nAPPLY THESE OPERATOR PREFERENCES:\n" + "\n".join(
            [f"- {r}" for r in self.learned_rules]
        )

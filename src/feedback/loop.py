import json
import os
from pydantic import BaseModel
from typing import List

class EditRecord(BaseModel):
    doc_id: str
    original_draft: str
    edited_draft: str

class FeedbackLoop:
    def __init__(self, rules_file: str = "data/learned_rules.json"):
        self.rules_file = rules_file
        self.learned_rules: List[str] = self._load_rules()

    def _load_rules(self) -> List[str]:
        if not os.path.exists(self.rules_file):
            return []
        try:
            with open(self.rules_file, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return []

    def _save_rules(self) -> None:
        os.makedirs(os.path.dirname(self.rules_file), exist_ok=True)
        with open(self.rules_file, "w") as f:
            json.dump(self.learned_rules, f, indent=2)

    def process_edit(self, record: EditRecord) -> str:
        # For the assessment scope, we simulate rule extraction.
        # In production, this would route to an LLM prompt asking:
        # "Compare these two drafts and extract a 1-sentence reusable formatting rule."

        extracted_rule = None

        if "CONFIDENTIAL" in record.edited_draft and "CONFIDENTIAL" not in record.original_draft:
            extracted_rule = "Always prepend summaries with a CONFIDENTIALity notice."

        if extracted_rule and extracted_rule not in self.learned_rules:
            self.learned_rules.append(extracted_rule)
            self._save_rules()
            return f"Learned new rule: {extracted_rule}"

        return "Edit logged; no new reusable pattern extracted."

    def get_active_rules(self) -> str:
        if not self.learned_rules:
            return ""
        return "\nOperator Preferences to Apply:\n" + "\n".join([f"- {r}" for r in self.learned_rules])
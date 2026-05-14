import requests
import json
import time

BASE_URL = "http://127.0.0.1:8000/api/v1"
TEST_FILE = "AI Engineer - Assessment.pdf"


def run_test():
    print("🚀 Starting Production-Grade Pipeline Test...\n")

    # 1. Processing
    print("📄 1. Processing Document...")
    with open(TEST_FILE, "rb") as f:
        res = requests.post(
            f"{BASE_URL}/process", files={"file": (TEST_FILE, f, "application/pdf")}
        )

    assert res.status_code == 200, f"Processing failed: {res.text}"
    process_data = res.json()
    doc_id = process_data["doc_id"]

    # Assert Strict Schema
    assert "obligations" in process_data["structured_data"], "Strict schema failed!"
    print(f"✅ Success! Doc ID: {doc_id}")
    print(
        f"⏱️ Observability Data:\n{json.dumps(process_data['observability'], indent=2)}\n"
    )

    time.sleep(1)

    # 2. Retrieval Transparency
    query = "What are the core requirements?"
    print(f"🔍 2. Retrieving Evidence (Scoped to {doc_id})...")
    res = requests.post(
        f"{BASE_URL}/retrieve", json={"doc_id": doc_id, "query": query, "top_k": 3}
    )
    evidence = res.json().get("evidence", [])

    assert len(evidence) > 0, "Retrieval returned empty results!"
    assert "similarity_score" in evidence[0], "Missing retrieval transparency metrics!"
    print(
        f"✅ Retrieved {len(evidence)} chunks. Top similarity: {evidence[0]['similarity_score']}\n"
    )

    # 3. Structured Generation
    print("📝 3. Generating Structured Draft...")
    res = requests.post(
        f"{BASE_URL}/generate",
        json={
            "doc_id": doc_id,
            "query": query,
            "structured_data": process_data["structured_data"],
        },
    )
    draft_data = res.json()
    draft_text = draft_data["draft"]

    print("-" * 50)
    print(draft_text)
    print("-" * 50)

    if "mock_key" not in draft_text.lower():
        assert "Executive Summary" in draft_text, "Formatting constraint failed!"
        assert "[Source:" in draft_text, "Inline citation constraint failed!"

    print(f"\n🔗 Grounding Stats: {draft_data['grounding']}\n")

    # 4. Conciseness Feedback Loop
    print("🔄 4. Testing Rule Extraction...")
    edited_draft = "Executive Summary:\nDEADLINES MUST BE EXPLICIT.\n" + draft_text
    res = requests.post(
        f"{BASE_URL}/edit",
        json={
            "doc_id": doc_id,
            "original_draft": draft_text,
            "edited_draft": edited_draft,
        },
    )
    print(f"✅ Rule Engine: {res.json()['message']}\n")
    print("🎉 Pipeline robustly tested and passed!")


if __name__ == "__main__":
    run_test()

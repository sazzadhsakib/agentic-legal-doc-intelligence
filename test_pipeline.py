import requests
import json
import time

BASE_URL = "http://127.0.0.1:8000/api/v1"
TEST_FILE = "AI Engineer - Assessment.pdf"


def run_test():
    print("🚀 Starting Pipeline Test...\n")

    # 1. Test Document Processing & Ingestion
    print("📄 1. Uploading and Processing Document (This takes a moment for OCR)...")
    with open(TEST_FILE, "rb") as f:
        files = {"file": (TEST_FILE, f, "application/pdf")}
        res = requests.post(f"{BASE_URL}/process", files=files)

    if res.status_code != 200:
        print(f"❌ Processing failed: {res.text}")
        return

    process_data = res.json()
    doc_id = process_data["doc_id"]
    structured_data = process_data["structured_data"]

    print(f"✅ Success! Doc ID: {doc_id}")
    print("\n--- OCR Text Snippet ---")
    print(process_data.get("raw_text_snippet", "No text returned"))
    print("------------------------\n")
    print(f"📊 Extracted Entities: {json.dumps(structured_data, indent=2)}\n")

    # Give ChromaDB a split second to settle
    time.sleep(1)

    # 2. Test Retrieval
    query = "What are the core requirements and the deadline for the assessment?"
    print(f"🔍 2. Retrieving Evidence for Query: '{query}'")
    res = requests.post(f"{BASE_URL}/retrieve", json={"query": query, "top_k": 3})
    evidence = res.json().get("evidence", [])
    print(f"✅ Retrieved {len(evidence)} chunks of evidence.\n")

    # 3. Test Draft Generation
    print("📝 3. Generating Grounded Draft...")
    gen_payload = {"doc_id": doc_id, "query": query, "structured_data": structured_data}
    res = requests.post(f"{BASE_URL}/generate", json=gen_payload)
    draft_data = res.json()
    original_draft = draft_data["draft"]
    print("✅ Draft Generated:\n")
    print("-" * 40)
    print(original_draft)
    print("-" * 40)
    print(f"\n🔗 Sources Used: {draft_data['grounding_sources']}\n")

    # 4. Test Operator Feedback Loop
    print("🔄 4. Testing Feedback Loop (Operator adds CONFIDENTIALity notice)...")
    edited_draft = "CONFIDENTIAL\n" + original_draft

    edit_payload = {
        "doc_id": doc_id,
        "original_draft": original_draft,
        "edited_draft": edited_draft,
    }
    res = requests.post(f"{BASE_URL}/edit", json=edit_payload)
    print(f"✅ Feedback System Response: {res.json()['message']}\n")

    print("🎉 Pipeline test complete!")


if __name__ == "__main__":
    run_test()

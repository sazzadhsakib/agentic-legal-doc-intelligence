from fastapi import FastAPI, UploadFile, File
from src.generation.drafter import DraftGenerator
from pydantic import BaseModel
from src.ocr.processor import DocumentProcessor
from src.retrieval.store import EvidenceRetriever
from src.feedback.loop import FeedbackLoop, EditRecord
import os
import uuid

app = FastAPI(title="PSL Assessment API")

feedback_loop = FeedbackLoop()
drafter = DraftGenerator()
processor = DocumentProcessor()
retriever = EvidenceRetriever()


class GenerateRequest(BaseModel):
    doc_id: str
    query: str
    structured_data: dict


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/api/v1/process")
async def process_document(file: UploadFile = File(...)):
    file_path = f"data/{file.filename}"
    doc_id = str(uuid.uuid4())

    with open(file_path, "wb") as f:
        f.write(await file.read())

    extracted = processor.process_pdf(file_path)
    os.remove(file_path)

    retriever.ingest_document(
        doc_id=doc_id, text=extracted.raw_text, metadata={"filename": file.filename}
    )

    return {
        "doc_id": doc_id,
        "status": "processed and ingested",
        "structured_data": extracted.structured_data,
        "raw_text_snippet": extracted.raw_text[:500] + "...",  # <-- ADD THIS LINE
    }


@app.post("/api/v1/retrieve")
async def retrieve_evidence(req: QueryRequest):
    evidence = retriever.retrieve_evidence(req.query, req.top_k)
    return {"query": req.query, "evidence": evidence}


@app.post("/api/v1/generate")
async def generate_draft(req: GenerateRequest):
    # 1. Retrieve the grounding evidence
    evidence = retriever.retrieve_evidence(req.query, top_k=4)

    # 2. Generate the draft
    draft = drafter.generate_summary(
        query=req.query, structured_data=req.structured_data, evidence=evidence
    )

    return {
        "status": "success",
        "query": req.query,
        "draft": draft.content,
        "grounding_sources": draft.sources_used,
    }


@app.post("/api/v1/edit")
async def submit_edit(record: EditRecord):
    result = feedback_loop.process_edit(record)
    return {"status": "success", "message": result}

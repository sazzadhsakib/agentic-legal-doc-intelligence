import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from src.ocr.processor import DocumentProcessor
from src.retrieval.store import EvidenceRetriever
from src.generation.drafter import DraftGenerator
from src.feedback.loop import FeedbackLoop, EditRecord

app = FastAPI(title="Agentic Legal Intelligence API")

processor = DocumentProcessor()
retriever = EvidenceRetriever()
feedback_loop = FeedbackLoop()
drafter = DraftGenerator()


class GenerateRequest(BaseModel):
    doc_id: str
    query: str
    structured_data: dict


class QueryRequest(BaseModel):
    doc_id: str
    query: str
    top_k: int = 3


@app.post("/api/v1/process")
async def process_document(file: UploadFile = File(...)):
    doc_id = str(uuid.uuid4())
    safe_filename = f"{doc_id}_{file.filename.replace('/', '_').replace('..', '')}"
    file_path = os.path.join("data", safe_filename)

    os.makedirs("data", exist_ok=True)

    try:
        with open(file_path, "wb") as f:
            f.write(await file.read())

        extracted = processor.process_pdf(file_path)

        chunks_indexed = retriever.ingest_document(
            doc_id=doc_id, text=extracted.raw_text, metadata={"filename": safe_filename}
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Processing pipeline failed: {str(e)}"
        )
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

    return {
        "doc_id": doc_id,
        "status": "success",
        "observability": {"chunks_indexed": chunks_indexed, **extracted.metadata},
        "structured_data": extracted.structured_data,
        "raw_text_snippet": extracted.raw_text[:500] + "...",
    }


@app.post("/api/v1/retrieve")
async def retrieve_evidence(req: QueryRequest):
    try:
        evidence = retriever.retrieve_evidence(req.query, req.doc_id, req.top_k)
        return {
            "query": req.query,
            "doc_id": req.doc_id,
            "results_found": len(evidence),
            "evidence": evidence,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.post("/api/v1/generate")
async def generate_draft(req: GenerateRequest):
    try:
        evidence = retriever.retrieve_evidence(req.query, req.doc_id, top_k=4)
        draft = drafter.generate_summary(
            query=req.query, structured_data=req.structured_data, evidence=evidence
        )
        return {
            "status": "success",
            "doc_id": req.doc_id,
            "draft": draft.content,
            "grounding": {
                "sources_provided": len(evidence),
                "sources_used": draft.sources_used,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/api/v1/edit")
async def submit_edit(record: EditRecord):
    try:
        result = feedback_loop.process_edit(record)
        return {"status": "success", "message": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feedback loop failed: {str(e)}")

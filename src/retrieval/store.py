import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Any


class EvidenceRetriever:
    def __init__(self, persist_directory: str = "./data/chroma_db"):
        self.chroma_client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.chroma_client.get_or_create_collection(name="legal_docs")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ".", " "]
        )

    def ingest_document(
        self, doc_id: str, text: str, metadata: Dict[str, Any] = None
    ) -> int:
        if not text.strip():
            return 0

        # IDEMPOTENCY: Prevent duplicate chunks if doc is re-ingested
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

        chunks = self.text_splitter.split_text(text)
        safe_metadata = {
            k: v
            for k, v in (metadata or {}).items()
            if isinstance(v, (str, int, float, bool))
        }

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {"doc_id": doc_id, "chunk_index": i, **safe_metadata}
            for i in range(len(chunks))
        ]
        embeddings = self.embedding_model.encode(chunks).tolist()

        self.collection.add(
            ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas
        )
        return len(chunks)

    def retrieve_evidence(
        self, query: str, doc_id: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_model.encode([query]).tolist()

        # Added include=['distances'] for transparency
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where={"doc_id": doc_id},
            include=["documents", "metadatas", "distances"],
        )

        evidence = []
        if results.get("documents") and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                evidence.append(
                    {
                        "id": results["ids"][0][i],
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        # Lower distance = higher similarity (L2 metric)
                        "similarity_score": round(
                            1.0 - (results["distances"][0][i] / 2), 3
                        ),
                        "retrieval_rank": i + 1,
                    }
                )

        return evidence

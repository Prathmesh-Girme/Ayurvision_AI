import os
import json
import sqlite3
import numpy as np
from pathlib import Path
try:
    from config import VECTOR_DB_DIR, EMBEDDING_MODEL_NAME
except ImportError:
    from AyurVision_AI.config import VECTOR_DB_DIR, EMBEDDING_MODEL_NAME

class FallbackEncoder:
    """Simple bag-of-words / hash vectorizer fallback when sentence_transformers is unavailable."""
    def encode(self, texts, show_progress_bar=False, convert_to_numpy=True):
        embeddings = []
        for text in texts:
            vec = np.zeros(384, dtype=np.float32)
            words = text.lower().split()
            for w in words:
                idx = hash(w) % 384
                vec[idx] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            embeddings.append(vec)
        return np.array(embeddings) if convert_to_numpy else embeddings

class VectorDBManager:
    """
    Module 6: Vector Database Store Manager
    Uses ChromaDB (PersistentClient) as primary vector database engine
    for embedding storage, document chunking, and fast similarity search.
    Includes SQLite fallback for maximum reliability.
    """

    def __init__(self, db_dir: Path = VECTOR_DB_DIR):
        self.db_dir = db_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.use_chroma = False

        # Attempt initializing ChromaDB Persistent Client
        try:
            import chromadb
            chroma_path = str(self.db_dir / "chroma_db")
            self.chroma_client = chromadb.PersistentClient(path=chroma_path)
            self.collection = self.chroma_client.get_or_create_collection(
                name="ayurvedic_knowledge_base",
                metadata={"hnsw:space": "cosine"}
            )
            self.use_chroma = True
            print(f"[VectorDBManager] Successfully initialized ChromaDB persistent vector database at {chroma_path}")
        except Exception as e:
            print(f"[VectorDBManager Warning] ChromaDB initialization skipped/failed ({e}). Using SQLite Vector Engine.")
            self.use_chroma = False

        # Fallback Encoder & SQLite Setup
        self.db_file = self.db_dir / "ayurvision_vectors.db"
        if self.use_chroma:
            self.encoder = FallbackEncoder()
        else:
            try:
                from sentence_transformers import SentenceTransformer
                self.encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
            except (Exception, BaseException, SystemExit) as e:
                print(f"[VectorDBManager Note] Using 384-dim FallbackEncoder ({e})")
                self.encoder = FallbackEncoder()

        self._init_sqlite_db()

    def _init_sqlite_db(self):
        conn = sqlite3.connect(str(self.db_file))
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                page INTEGER,
                embedding BLOB NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def add_chunks(self, chunks: list):
        if not chunks:
            return

        # 1. Store in ChromaDB
        if self.use_chroma:
            try:
                documents = [c["text"] for c in chunks]
                metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]
                ids = [f"chunk_{i}_{hash(c['text'])}" for i, c in enumerate(chunks)]

                # Generate embeddings if needed
                embeddings = self.encoder.encode(documents, convert_to_numpy=True).tolist()
                self.collection.add(
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    ids=ids
                )
                print(f"[VectorDBManager] Successfully added {len(chunks)} chunks to ChromaDB collection.")
            except Exception as e:
                print(f"[VectorDBManager Warning] Failed inserting into ChromaDB ({e}).")

        # 2. Store in SQLite Vector Engine as Backup
        conn = sqlite3.connect(str(self.db_file))
        cursor = conn.cursor()
        texts = [c["text"] for c in chunks]
        embeddings = self.encoder.encode(texts, show_progress_bar=False, convert_to_numpy=True)

        for chunk, emb in zip(chunks, embeddings):
            emb_blob = emb.astype(np.float32).tobytes()
            cursor.execute("""
                INSERT INTO document_chunks (text, source, page, embedding)
                VALUES (?, ?, ?, ?)
            """, (chunk["text"], chunk["source"], chunk["page"], emb_blob))
        
        conn.commit()
        conn.close()

    def search(self, query: str, plant_name: str = None, top_k: int = 4) -> list:
        """
        Performs semantic similarity search across document chunks.
        Uses ChromaDB if available, otherwise SQLite Cosine Similarity.
        """
        # Try ChromaDB Search
        if self.use_chroma:
            try:
                query_emb = self.encoder.encode([query], convert_to_numpy=True).tolist()
                results = self.collection.query(
                    query_embeddings=query_emb,
                    n_results=top_k * 2
                )
                
                retrieved_chunks = []
                if results and results.get("documents") and results["documents"][0]:
                    docs = results["documents"][0]
                    metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
                    dists = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

                    for text, meta, dist in zip(docs, metas, dists):
                        # Filter out weak matches with distance > 1.25
                        if dist > 1.25:
                            continue
                        source = meta.get("source", "Ayurvedic Monograph")
                        page = meta.get("page", 1)
                        if plant_name and plant_name.lower() not in text.lower():
                            continue
                        retrieved_chunks.append({
                            "text": text,
                            "source": source,
                            "page": page
                        })
                        if len(retrieved_chunks) >= top_k:
                            break

                if retrieved_chunks:
                    return retrieved_chunks
            except Exception as e:
                print(f"[VectorDBManager Warning] ChromaDB search error ({e}). Falling back to SQLite.")

        # SQLite Cosine Similarity Fallback
        conn = sqlite3.connect(str(self.db_file))
        cursor = conn.cursor()
        cursor.execute("SELECT id, text, source, page, embedding FROM document_chunks")
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return []

        query_emb = self.encoder.encode([query], convert_to_numpy=True)[0].astype(np.float32)
        results = []

        for row in rows:
            r_id, text, source, page, emb_blob = row
            doc_emb = np.frombuffer(emb_blob, dtype=np.float32)
            if doc_emb.shape[0] != query_emb.shape[0]:
                continue
            similarity = float(np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb) + 1e-9))
            
            if plant_name and plant_name.lower() not in text.lower():
                similarity *= 0.5

            results.append({
                "id": r_id,
                "text": text,
                "source": source,
                "page": page,
                "similarity": similarity
            })

        results.sort(key=lambda x: x["similarity"], reverse=True)
        # Filter out weak matches below similarity threshold (0.35)
        filtered = [r for r in results if r["similarity"] >= 0.35]
        return filtered[:top_k]

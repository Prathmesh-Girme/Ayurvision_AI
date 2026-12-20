import os
from pathlib import Path
try:
    from config import KNOWLEDGE_BASE_DIR
except ImportError:
    from AyurVision_AI.config import KNOWLEDGE_BASE_DIR

class DocumentIngestor:
    """
    Module 6: PDF Ingestion Engine
    Parses Ayurvedic pharmacopoeia PDFs (API, AFI, Kirtikar & Basu, WHO Fitoterapia)
    and extracts structured chunks with plant species metadata tags.
    """

    def __init__(self, kb_dir: Path = KNOWLEDGE_BASE_DIR):
        self.kb_dir = kb_dir

    def extract_text_chunks(self) -> list:
        """
        Extracts text from all PDFs in KnowledgeBase directory.
        Returns list of dicts: [{"text": str, "source": str, "page": int}]
        """
        chunks = []
        if not self.kb_dir.exists():
            abs_path = self.kb_dir.resolve()
            print(f"[DocumentIngestor] Warning: KB directory does not exist at {abs_path}.")
            print("  -> Hint: Place Ayurvedic pharmacopoeia PDF files in this directory to enable PDF-based RAG. The system will use the built-in knowledge base as fallback.")
            return chunks

        # Graceful check for pypdf / PyPDF2
        pypdf_module = None
        try:
            import pypdf
            pypdf_module = pypdf
        except ImportError:
            try:
                import PyPDF2 as pypdf
                pypdf_module = pypdf
            except ImportError:
                print("[DocumentIngestor Warning] Neither 'pypdf' nor 'PyPDF2' is installed. PDF document parsing will be skipped.")
                print("  -> To enable full PDF pharmacopoeia indexing, run: pip install pypdf")
                return chunks

        pdf_files = list(self.kb_dir.glob("*.pdf"))
        for pdf_path in pdf_files:
            try:
                reader = pypdf_module.PdfReader(str(pdf_path))
                num_pages = len(reader.pages)
                print(f"[DocumentIngestor] Processing {pdf_path.name} ({num_pages} pages)...")
                
                # Extract text pages (limit to first 100 pages per PDF for fast indexing)
                for page_idx in range(min(num_pages, 100)):
                    text = reader.pages[page_idx].extract_text()
                    if text and len(text.strip()) > 50:
                        paragraphs = text.split("\n\n")
                        for p in paragraphs:
                            clean_p = p.strip()
                            if len(clean_p) > 80:
                                chunks.append({
                                    "text": clean_p,
                                    "source": pdf_path.name,
                                    "page": page_idx + 1
                                })
            except Exception as e:
                print(f"[DocumentIngestor] Error reading {pdf_path.name}: {e}")

        print(f"[DocumentIngestor] Successfully extracted {len(chunks)} total text chunks.")
        return chunks

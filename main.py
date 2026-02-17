import os
from dotenv import load_dotenv

# Load from .env.local file
load_dotenv('.env.local')  # Specify the exact file name

# Get API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Verify keys are loaded
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env.local")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env.local")

print("✅ API Keys loaded successfully")  # Optional: for debugging


from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional
import shutil
from pathlib import Path
import json
import base64
import mimetypes
import fitz  # PyMuPDF — extracts images from PDFs
from datetime import datetime

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader,
    CSVLoader, UnstructuredExcelLoader, UnstructuredPowerPointLoader,
    UnstructuredHTMLLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
import chromadb

GROQ_MODEL = "llama-3.3-70b-versatile"

UPLOAD_DIR = Path("uploads")
DB_DIR     = Path("chroma_db")
HISTORY_FILE = Path("chat_history.json")
UPLOAD_DIR.mkdir(exist_ok=True)
DB_DIR.mkdir(exist_ok=True)

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

# ==================== LLM ====================
def get_llm():
    return ChatGroq(
        model=GROQ_MODEL, api_key=GROQ_API_KEY,
        temperature=0.3, streaming=True, max_tokens=4096
    )

# ==================== EMBEDDINGS (local) ====================
embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

retriever = None
# Track which files are currently indexed
indexed_files: List[str] = []

# ==================== MODELS ====================
class ChatRequest(BaseModel):
    question: str
    chatId: Optional[str] = None
    model: Optional[str] = None
    documentContext: Optional[List[str]] = None

# ==================== CHAT HISTORY ====================
def save_history(messages):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump({"last_updated": datetime.now().isoformat(), "messages": messages},
                  f, ensure_ascii=False, indent=2)

def load_history():
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f).get("messages", [])
        except:
            return []
    return []

# ==================== CLEAR VECTORSTORE ====================
def clear_vectorstore():
    """Wipe Chroma DB completely — called before each fresh upload session"""
    global retriever
    import shutil as _shutil
    if DB_DIR.exists():
        _shutil.rmtree(DB_DIR)
    DB_DIR.mkdir(exist_ok=True)
    retriever = None
    print("🗑️  Vectorstore cleared.")

# ==================== VISION HELPER ====================
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

def describe_image_bytes(image_bytes: bytes, mime_type: str, hint: str = "") -> str:
    """Send raw image bytes to Groq Vision → return description text"""
    from langchain_core.messages import HumanMessage
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    prompt_text = (
        f"{'Context: ' + hint + '. ' if hint else ''}"
        "Analyze this image and extract ALL information: any visible text, "
        "step numbers, instructions, ingredients, diagrams, labels, and descriptions. "
        "Be thorough and structured."
    )

    # Try Groq Vision
    try:
        vision_llm = ChatGroq(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            api_key=GROQ_API_KEY, temperature=0.1, max_tokens=2048
        )
        msg = HumanMessage(content=[
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
            {"type": "text", "text": prompt_text}
        ])
        return vision_llm.invoke([msg]).content
    except Exception as e:
        print(f"⚠️ Groq Vision failed: {e}")

    # Fallback: Gemini Vision
    if GOOGLE_API_KEY and "paste" not in GOOGLE_API_KEY:
        try:
            vision_llm = ChatGoogleGenerativeAI(
                model="gemini-2.0-flash", google_api_key=GOOGLE_API_KEY
            )
            msg = HumanMessage(content=[
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}},
                {"type": "text", "text": prompt_text}
            ])
            return vision_llm.invoke([msg]).content
        except Exception as e:
            print(f"⚠️ Gemini Vision failed: {e}")

    return "[Image content could not be extracted — configure a vision API key]"

# ==================== PDF PROCESSING (text + image pages) ====================
def process_pdf(file_path: Path) -> List[Document]:
    """
    Smart PDF processor:
    1. Try PyPDFLoader for text-based pages
    2. For pages with little/no text (image-based), render page as image → Vision LLM
    """
    docs = []
    filename = file_path.name

    try:
        pdf = fitz.open(str(file_path))
        print(f"📄 PDF has {len(pdf)} page(s): {filename}")

        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text().strip()

            # ✅ If page has meaningful text — use it directly
            if len(text) > 100:
                docs.append(Document(
                    page_content=text,
                    metadata={"source": str(file_path), "page": page_num, "filename": filename}
                ))
                print(f"  Page {page_num}: text extracted ({len(text)} chars)")

            else:
                # ✅ Image-based page — render to PNG → Vision LLM
                print(f"  Page {page_num}: image-based, sending to Vision...")
                mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
                pix = page.get_pixmap(matrix=mat)
                img_bytes = pix.tobytes("png")

                description = describe_image_bytes(
                    img_bytes, "image/png",
                    hint=f"Page {page_num} of document '{filename}'"
                )

                docs.append(Document(
                    page_content=f"[Page {page_num} - visual content]\n{description}",
                    metadata={"source": str(file_path), "page": page_num,
                              "filename": filename, "type": "image_page"}
                ))
                print(f"  Page {page_num}: vision extracted {len(description)} chars")

        pdf.close()

    except Exception as e:
        print(f"❌ PDF processing error: {e}")
        # Final fallback — plain PyPDFLoader
        try:
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
            print(f"  Fallback PyPDFLoader: {len(docs)} pages")
        except Exception as e2:
            print(f"❌ PyPDFLoader also failed: {e2}")

    return docs

# ==================== PROCESS SINGLE FILE ====================
def process_single_file(file: UploadFile) -> List[Document]:
    file_path = UPLOAD_DIR / file.filename
    docs = []

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    ext = Path(file.filename).suffix.lower()

    try:
        # Image files
        if ext in IMAGE_EXTENSIONS:
            with open(file_path, "rb") as f:
                img_bytes = f.read()
            mime_type, _ = mimetypes.guess_type(str(file_path))
            description = describe_image_bytes(img_bytes, mime_type or "image/jpeg")
            docs.append(Document(
                page_content=description,
                metadata={"source": str(file_path), "type": "image", "filename": file.filename}
            ))
            print(f"✅ Image processed: {file.filename}")
            return docs

        # ✅ PDF — smart text+vision processing
        elif ext == ".pdf":
            docs = process_pdf(file_path)

        # Word
        elif ext in (".docx", ".doc"):
            loader = UnstructuredWordDocumentLoader(str(file_path))
            docs = loader.load()

        # Plain text
        elif ext == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            docs = loader.load()

        # CSV
        elif ext == ".csv":
            loader = CSVLoader(str(file_path))
            docs = loader.load()

        # Excel
        elif ext in (".xlsx", ".xls"):
            loader = UnstructuredExcelLoader(str(file_path), mode="elements")
            docs = loader.load()

        # PowerPoint
        elif ext in (".pptx", ".ppt"):
            loader = UnstructuredPowerPointLoader(str(file_path))
            docs = loader.load()

        # HTML
        elif ext in (".html", ".htm"):
            loader = UnstructuredHTMLLoader(str(file_path))
            docs = loader.load()

        # Markdown
        elif ext == ".md":
            loader = TextLoader(str(file_path), encoding="utf-8")
            docs = loader.load()

        # JSON
        elif ext == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                content = json.dumps(json.load(f), indent=2)
            docs = [Document(
                page_content=content,
                metadata={"source": str(file_path), "filename": file.filename}
            )]

        # Unknown → try as text
        else:
            try:
                loader = TextLoader(str(file_path), encoding="utf-8")
                docs = loader.load()
                print(f"⚠️ Unknown ext '{ext}', treated as text: {file.filename}")
            except:
                print(f"❌ Cannot process: {file.filename}")
                return []

        if docs:
            print(f"✅ Total: {len(docs)} document(s) from '{file.filename}'")
        else:
            print(f"⚠️ No content extracted from: {file.filename}")

    except Exception as e:
        print(f"❌ Error: {file.filename}: {e}")

    return docs

# ==================== BUILD VECTORSTORE ====================
def build_vectorstore(new_docs: List[Document], replace: bool = False):
    """
    replace=True  → wipe DB first (new upload session)
    replace=False → add to existing (multiple files in one session)
    """
    global retriever

    if not new_docs:
        return

    if replace:
        clear_vectorstore()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(new_docs)
    print(f"📦 Indexing {len(chunks)} chunks...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR)
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    print("✅ Vectorstore ready.")

# ==================== FORMAT DOCS ====================
def format_docs(docs):
    if not docs:
        return "No relevant document content found."
    return "\n\n".join(
        f"[From: {Path(doc.metadata.get('source', 'unknown')).name}"
        f"{', Page ' + str(doc.metadata['page']) if 'page' in doc.metadata else ''}]\n"
        f"{doc.page_content.strip()}"
        for doc in docs
    )

# ==================== PROMPT ====================
prompt = ChatPromptTemplate.from_template(
    """You are DocuChat AI — an intelligent document analysis assistant.

Document Context:
{context}

User Question: {question}

Instructions:
- Answer using ONLY the document context provided above
- Be specific, detailed, and thorough
- For summaries, cover all key points from the context
- Cite page numbers or source names when relevant
- If the context doesn't contain relevant info, say so clearly

Answer:"""
)

# ==================== CHAIN ====================
def create_chain():
    llm = get_llm()
    context_step = (
        retriever | RunnableLambda(format_docs)
        if retriever
        else RunnableLambda(lambda _: "No documents uploaded yet.")
    )
    return (
        {"context": context_step, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

# ==================== ENDPOINTS ====================

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    print(f"\n📁 Upload: '{file.filename}' | {file.content_type}")

    docs = process_single_file(file)

    if not docs:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract content from '{file.filename}'."
        )

    # ✅ replace=True — wipe old docs, only keep THIS upload
    # Change to replace=False if you want to keep accumulating docs
    build_vectorstore(docs, replace=True)

    indexed_files.clear()
    indexed_files.append(file.filename)

    return {
        "message": f"Successfully processed '{file.filename}'",
        "pages": len(docs),
        "filename": file.filename
    }


@app.post("/upload-multiple")
async def upload_multiple(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    all_docs = []
    results = []
    first = True

    for file in files:
        docs = process_single_file(file)
        all_docs.extend(docs)
        results.append({
            "filename": file.filename,
            "pages": len(docs),
            "status": "success" if docs else "failed"
        })

    if all_docs:
        build_vectorstore(all_docs, replace=True)

    return {"results": results, "total_pages": len(all_docs)}


@app.post("/chat")
async def chat(request: ChatRequest):
    async def stream():
        try:
            chain = create_chain()
            for chunk in chain.stream(request.question):
                yield chunk
        except Exception as e:
            err = str(e)
            if "401" in err or "invalid_api_key" in err.lower():
                yield "⚠️ Invalid Groq API key. Get a free one at https://console.groq.com"
            else:
                yield f"⚠️ Error: {err}"

    return StreamingResponse(stream(), media_type="text/plain")


@app.get("/history")
async def get_history():
    return load_history()

@app.post("/history")
async def save_history_endpoint(data: dict):
    save_history(data.get("messages", []))
    return {"status": "saved"}

@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    return {"status": "deleted", "id": doc_id}

@app.get("/")
def home():
    return {
        "message": "DocuChat AI running!",
        "llm": GROQ_MODEL,
        "indexed_files": indexed_files,
        "supported_formats": [
            "PDF (text + image pages)", "DOCX", "DOC", "TXT", "CSV",
            "XLSX", "XLS", "PPTX", "PPT", "HTML", "MD", "JSON",
            "JPG", "PNG", "WEBP", "GIF", "BMP"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
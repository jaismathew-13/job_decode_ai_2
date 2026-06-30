import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# Import local modules
from document_loader import extract_text_from_pdf, create_documents
from rag_chain import build_and_save_index, query_rag_chain, clear_rag_index

app = FastAPI(
    title="AI Job Description Analyzer & Assistant API",
    description="FastAPI Backend for JD analysis using RAG",
    version="1.0.0"
)

# Configure CORS to allow access from any origin (e.g., Gradio frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic schemas
class QuestionRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

# Endpoints
@app.get("/")
def read_root():
    """
    Health check endpoint.
    """
    return {"status": "running"}


@app.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_job_description(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None)
):
    """
    Accepts a PDF file OR a text input, extracts the content,
    splits it into chunks, embeds it, and stores it in the FAISS vector database.
    """
    extracted_text = ""
    source_name = ""

    # Check if a file was uploaded
    if file is not None:
        filename = file.filename.lower()
        if not (filename.endswith(".pdf") or filename.endswith(".txt")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only .pdf and .txt files are supported."
            )
        
        file_bytes = await file.read()
        source_name = file.filename
        
        if filename.endswith(".pdf"):
            try:
                extracted_text = extract_text_from_pdf(file_bytes)
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to parse PDF file: {str(e)}"
                )
        else: # plain text file
            try:
                extracted_text = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    extracted_text = file_bytes.decode("latin-1")
                except Exception as e:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Failed to decode text file. Ensure it is UTF-8 or Latin-1 encoded."
                    )
    
    # Otherwise check if raw text was pasted in the form
    elif text is not None and text.strip() != "":
        extracted_text = text.strip()
        source_name = "pasted_text"
        
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must provide either an uploaded file (PDF/TXT) or pasted text."
        )

    if not extracted_text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The provided document or text is empty."
        )

    # Convert text to Document schema and process RAG indexing
    try:
        documents = create_documents(extracted_text, source_name)
        build_and_save_index(documents)
        return {
            "status": "success",
            "message": f"Successfully indexed job description from {source_name}.",
            "character_count": len(extracted_text)
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG indexing failed: {str(e)}"
        )


@app.post("/ask", response_model=AskResponse)
def ask_question(request: QuestionRequest):
    """
    RAG QA endpoint. Queries the vector database and generates an answer using LLM.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty."
        )
    
    answer = query_rag_chain(request.question)
    return AskResponse(answer=answer)


@app.delete("/clear")
def clear_database():
    """
    Deletes the active vector database index from disk.
    """
    cleared = clear_rag_index()
    if cleared:
        return {"status": "success", "message": "Vector database cleared successfully."}
    else:
        return {"status": "success", "message": "No active database found to clear."}


if __name__ == "__main__":
    import uvicorn
    # Load configuration from environment or default
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    
    print(f"Starting FastAPI server on http://{host}:{port}")
    uvicorn.run("main:app", host=host, port=port, reload=True)

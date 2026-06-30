import io
from typing import List
try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document
from pypdf import PdfReader

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extracts text content from raw PDF bytes using the pypdf library.
    
    Args:
        pdf_bytes (bytes): The raw bytes of the uploaded PDF file.
        
    Returns:
        str: The extracted text from all pages of the PDF.
    """
    pdf_file = io.BytesIO(pdf_bytes)
    reader = PdfReader(pdf_file)
    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def create_documents(text: str, source_name: str = "uploaded_file") -> List[Document]:
    """
    Wraps plain text in a LangChain Document structure.
    
    Args:
        text (str): The raw text of the job description.
        source_name (str): The source label for metadata tracking.
        
    Returns:
        List[Document]: A list containing a single LangChain Document object.
    """
    return [Document(page_content=text, metadata={"source": source_name})]

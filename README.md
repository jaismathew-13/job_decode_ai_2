# AI Job Description Analyzer & Assistant

A simple yet complete RAG-based AI chatbot application designed to analyze job descriptions. Paste or upload a job description (PDF or text) to automatically extract qualifications, skills, and duties, then converse with the chatbot to ask questions about the job.

This project utilizes a **FastAPI backend** for API routing and RAG pipelines and a **Gradio frontend** for a clean, interactive user interface.

---

## Folder Structure

```text
job-ai-chatbot/
│
├── backend/
│   ├── main.py              # FastAPI Application (API endpoints)
│   ├── rag_chain.py         # RAG pipeline: embeds text, saves/loads FAISS, queries LLM
│   ├── document_loader.py   # PDF text extraction and Document generation utility
│   ├── requirements.txt     # Backend Python package dependencies
│   └── .env                 # Environment variables config (API Keys, Host, Ports)
│
├── frontend/
│   └── app.py               # Gradio Frontend UI application
│
└── README.md                # Project documentation and deployment guide
```

---

## File Explanations

1. **`backend/document_loader.py`**: Reads raw PDF bytes using the `pypdf` library, extracts text content, and wraps it in LangChain `Document` schemas.
2. **`backend/rag_chain.py`**: Implements the RAG architecture. It loads local HuggingFace embeddings (`all-MiniLM-L6-v2`), chunks documents, creates/manages the FAISS index, detects jailbreak or prompt-injection attempts, and calls the Google Gemini or Groq API.
3. **`backend/main.py`**: Defines a FastAPI web server with REST endpoints:
   - `GET /`: Health check.
   - `POST /upload`: Uploads a PDF/text file or pasted text to build the FAISS vector index.
   - `POST /ask`: Performs similarity search on FAISS and generates an answer using LLM.
   - `DELETE /clear`: Clears the FAISS index folder.
4. **`frontend/app.py`**: A Gradio web app providing the upload panel, text paste block, status markers, and an interactive chatbot panel that calls the FastAPI backend.

---

## Local Setup & Installation

### Step 1: Clone or Copy the Files
Ensure you have the directory structure set up exactly as described above.

### Step 2: Set Up Environment Variables
Create a file named `.env` in the `backend/` folder (or edit the existing one):
```env
# Get a free Gemini API Key from: https://aistudio.google.com/
GEMINI_API_KEY=your_gemini_api_key_here

# OR get a free Groq API Key from: https://console.groq.com/
# GROQ_API_KEY=your_groq_api_key_here

# Server settings
HOST=127.0.0.1
PORT=8000
```
*Note: The backend will automatically detect which key is filled. If both are filled, Gemini is preferred.*

### Step 3: Install Backend Dependencies
Navigate to the project root directory and run:
```bash
pip install -r backend/requirements.txt
```

### Step 4: Install Frontend Dependencies
Since Gradio is required on the frontend, install it:
```bash
pip install gradio requests
```

---

## Running the Application Locally

To test your chatbot project locally, you must run **both** the backend and the frontend in separate terminal windows.

### 1. Start the FastAPI Backend
From the project root directory, run:
```bash
python backend/main.py
```
Or run directly from the `backend/` folder:
```bash
cd backend
uvicorn main:app --reload
```
The backend server will run on: `http://127.0.0.1:8000`

### 2. Start the Gradio Frontend
Open a new terminal window, navigate to the project root directory, and run:
```bash
python frontend/app.py
```
The frontend application will start on: `http://127.0.0.1:7860`

Open `http://127.0.0.1:7860` in your web browser to test!

---

## How the Frontend Connects with FastAPI

The frontend connects to the backend programmatically using Python's `requests` library. When you perform actions on the Gradio interface:
- **Uploading a Document**: `app.py` sends a multipart-form POST request to `http://127.0.0.1:8000/upload` containing the text content or PDF bytes. The backend processes it and returns `201 Created`.
- **Asking a Question**: `app.py` sends a JSON payload `{"question": "..."}` via POST to `http://127.0.0.1:8000/ask`. The backend processes the RAG search, calls the LLM, and sends back the answer.
- **Clearing Session**: `app.py` triggers a DELETE request to `http://127.0.0.1:8000/clear`, which tells the backend to remove the local FAISS index folder.

---

## Cloud Deployment Guide

Here are two options to host this application for your presentation:

### Option 1: Render Deployment (FastAPI Backend)
Render is an excellent platform for deploying FastAPI applications.

1. **Push Code to GitHub**: Create a repository on GitHub and upload your code.
2. **Create a Web Service**:
   - Go to [Render.com](https://render.com) and log in.
   - Click **New** -> **Web Service**.
   - Connect your GitHub repository.
3. **Configure Web Service**:
   - **Name**: `job-ai-backend`
   - **Root Directory**: `backend`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. **Add Environment Variables**:
   - Go to the **Environment** tab on Render.
   - Add key-value pairs:
     - `GEMINI_API_KEY`: *Your API Key*
     - `PORT`: `10000` (Render binds automatically, but it's safe to define)
5. **Deploy**: Render will build the image and deploy your API. Once online, it will give you a public URL (e.g., `https://job-ai-backend.onrender.com`).

---

### Option 2: HuggingFace Spaces Deployment (Complete App or Frontend)
HuggingFace Spaces is a free, quick way to host Gradio applications.

#### A. Direct Gradio App Deployment (Embedded Backend)
If you want to deploy the *entire* app as a single Python file on Spaces:
1. Create a HuggingFace account and visit [huggingface.co/spaces](https://huggingface.co/spaces).
2. Click **Create new Space**.
3. Choose SDK: **Gradio**.
4. Set the space as public or private.
5. In your space repository, you can upload `app.py` as `app.py`.
   *Note: If you run it directly on HF Spaces, you can import backend functions directly instead of calling FastAPI over HTTP, or you can run both in the same file.*
   *Alternatively, deploy the Gradio frontend to HuggingFace Spaces and point it to your Render backend.*

#### B. Frontend-only on HF Spaces (Connecting to Render)
1. Deploy your FastAPI backend to Render (Option 1) and get the public URL (e.g., `https://job-ai-backend.onrender.com`).
2. Create a Gradio Space on HuggingFace.
3. Upload `frontend/app.py` as `app.py`.
4. Create a `requirements.txt` file in your Space root containing:
   ```text
   gradio
   requests
   ```
5. In your HuggingFace Space settings:
   - Go to **Variables and Secrets**.
   - Create a **New Secret** or variable with name `BACKEND_URL` and value `https://job-ai-backend.onrender.com`.
6. HF Spaces will build and deploy the frontend automatically, linking it directly to your Render backend.

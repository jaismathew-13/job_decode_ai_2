import os
import gradio as gr
import requests

# FastAPI Backend URL - Can be configured via environment variable
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

def check_backend_connection():
    """
    Checks if the FastAPI backend is running.
    """
    try:
        response = requests.get(f"{BACKEND_URL}/")
        if response.status_code == 200:
            return True
    except Exception:
        pass
    return False


def normalize_history(history):
    """Convert chat history to Gradio's message format."""
    if not history:
        return []

    if isinstance(history[0], dict):
        return history

    normalized = []
    for item in history:
        if isinstance(item, dict):
            normalized.append(item)
        elif isinstance(item, tuple) and len(item) == 2:
            user_msg, assistant_msg = item
            normalized.append({"role": "user", "content": user_msg})
            normalized.append({"role": "assistant", "content": assistant_msg})
        else:
            normalized.append({"role": "assistant", "content": str(item)})
    return normalized


def upload_job_description(file_obj, text_input):
    """
    Sends the uploaded file or pasted text to the FastAPI /upload endpoint.
    """
    if not check_backend_connection():
        return "❌ **Error: Cannot connect to FastAPI backend.** Make sure the backend server is running."

    url = f"{BACKEND_URL}/upload"
    
    try:
        # Case 1: File is uploaded
        if file_obj is not None:
            file_name = file_obj.name
            with open(file_name, "rb") as f:
                files = {"file": (os.path.basename(file_name), f.read(), "application/octet-stream")}
                response = requests.post(url, files=files)
        
        # Case 2: Raw text is pasted
        elif text_input.strip() != "":
            payload = {"text": text_input.strip()}
            response = requests.post(url, data=payload)
            
        else:
            return "⚠️ **Warning: Please upload a PDF/TXT file OR paste some job description text first.**"
        
        if response.status_code == 201:
            res_data = response.json()
            return f"✅ **Success:** {res_data.get('message', 'Job description uploaded and indexed successfully.')}"
        else:
            res_data = response.json()
            return f"❌ **Error ({response.status_code}):** {res_data.get('detail', 'Unknown error occurred.')}"
            
    except Exception as e:
        return f"❌ **Exception occurred:** {str(e)}"


def ask_assistant(question, history):
    """
    Sends the user question to the FastAPI /ask endpoint and updates chat history.
    """
    if not question.strip():
        return "", history

    history = normalize_history(history)

    if not check_backend_connection():
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "❌ **Error: Cannot connect to FastAPI backend.** Please start the backend server."})
        return "", history

    url = f"{BACKEND_URL}/ask"
    payload = {"question": question}
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            answer = response.json().get("answer", "No answer received.")
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})
        else:
            detail = response.json().get("detail", "Error retrieving response.")
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": f"❌ **Backend Error ({response.status_code}):** {detail}"})
    except Exception as e:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": f"❌ **Connection Error:** {str(e)}"})
        
    return "", history


def clear_session():
    """
    Clears the backend vector database and resets the Gradio UI states.
    """
    status_msg = "🗑️ **Vector database cleared and session reset.**"
    if check_backend_connection():
        try:
            requests.delete(f"{BACKEND_URL}/clear")
        except Exception as e:
            status_msg = f"⚠️ Backend index might not have cleared: {str(e)}"
            
    return None, "", [], status_msg


# Custom CSS styling for a modern, sleek appearance
custom_css = """
.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto;
}
.header-box {
    text-align: center;
    padding: 24px;
    margin-bottom: 24px;
    background: linear-gradient(135deg, #3f51b5 0%, #1a237e 100%);
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
}
.header-box h1 {
    color: #ffffff !important;
    font-size: 2.2em !important;
    font-weight: 700 !important;
    margin-bottom: 10px !important;
}
.header-box p {
    color: #e8eaf6 !important;
    font-size: 1.1em !important;
    margin: 0 !important;
}
.status-markdown {
    font-size: 0.95em !important;
    padding: 10px;
    border-radius: 6px;
    background-color: #f5f5f5;
    border-left: 4px solid #3f51b5;
}
"""

# Build Gradio UI
with gr.Blocks() as demo:
    
    # Header Section
    gr.HTML(
        """
        <div class="header-box">
            <h1>AI Job Description Analyzer & Assistant</h1>
            <p>Upload a job description (PDF/Text) to automatically extract skills, qualifications, responsibilities, and query details via RAG</p>
        </div>
        """
    )
    
    with gr.Row():
        # Left Column - Upload Area
        with gr.Column(scale=4):
            gr.Markdown("### 📂 Step 1: Input Job Description")
            
            file_upload = gr.File(
                label="Upload Job Description File (.pdf or .txt)",
                file_types=[".pdf", ".txt"]
            )
            
            text_input = gr.Textbox(
                label="Or Paste Job Description Text",
                placeholder="Paste the job description details here...",
                lines=8
            )
            
            upload_btn = gr.Button("Upload & Build Vector Index", variant="primary")
            
            # Status Indicator
            upload_status = gr.Markdown(
                value="*Status: No document loaded yet. Please upload a file or paste text.*",
                elem_classes="status-markdown"
            )
            
        # Right Column - Chat Assistant Area
        with gr.Column(scale=6):
            gr.Markdown("### 💬 Step 2: Ask the JD Assistant")
            
            chatbot = gr.Chatbot(
                label="Assistant Chat History",
                height=380
            )
            
            question_box = gr.Textbox(
                label="Your Question",
                placeholder="Ask about qualifications, roles, benefits, etc...",
                lines=1
            )
            
            with gr.Row():
                ask_btn = gr.Button("Ask Assistant", variant="primary")
                clear_btn = gr.Button("Clear / Reset Session", variant="stop")

    # Wire up the event listeners
    
    # 1. File/Text Upload
    upload_btn.click(
        fn=upload_job_description,
        inputs=[file_upload, text_input],
        outputs=[upload_status]
    )
    
    # 2. Querying the Chatbot (via Enter key or Button Click)
    question_box.submit(
        fn=ask_assistant,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot]
    )
    ask_btn.click(
        fn=ask_assistant,
        inputs=[question_box, chatbot],
        outputs=[question_box, chatbot]
    )
    
    # 3. Clear Session and State
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[file_upload, text_input, chatbot, upload_status]
    )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-name", default="127.0.0.1", help="Gradio server host")
    parser.add_argument("--server-port", type=int, default=7860, help="Gradio server port")
    args = parser.parse_args()
    
    print(f"Starting Gradio frontend on http://{args.server_name}:{args.server_port}")
    demo.launch(server_name=args.server_name, server_port=args.server_port, css=custom_css, theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate"))

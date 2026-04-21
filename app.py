import gradio as gr
import os
from groq import Groq
import json
import uuid
from dotenv import load_dotenv
import base64
import mimetypes

def load_chat_history_from_json(filename="chat_history.json"):
    if not os.path.exists(filename):
        return {}
    try:
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
            
            # Migration check: if data is a list, migrate it
            if isinstance(data, list):
                if not data:
                    return {}
                legacy_id = str(uuid.uuid4())
                migrated = {legacy_id: {"title": "Legacy Chats", "history": data}}
                with open(filename, "w", encoding="utf-8") as fw:
                    json.dump(migrated, fw, indent=4, ensure_ascii=False)
                return migrated
                
            return data
    except Exception:
        return {}

def save_chat_history(session_id, history, filename="chat_history.json"):
    data = load_chat_history_from_json(filename)
    
    title = f"Session {session_id[:8]}" 
    if history:
        for msg in history:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                
                # Gradio 6 multimodal format (list of dicts)
                if isinstance(content, list):
                    text_parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
                    t = " ".join(text_parts)
                else:
                    t = str(content)
                    
                t = t.replace("🖼️ Image uploaded\n", "").strip()
                if t:
                    title = t[:30] + ("..." if len(t) > 30 else "")
                break
                
    data[session_id] = {
        "title": title,
        "history": history
    }
    
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        
    return filename

# Load API key
load_dotenv()
API_KEY = os.getenv("GROQ_API_KEY")

if not API_KEY:
    raise ValueError("Set GROQ_API_KEY in your .env file")

client = Groq(api_key=API_KEY)


# ---------------- SYSTEM PROMPT ----------------
def initialize_messages(mode="detailed", prompt_type="general"):
    base_instruction = """You are an expert prompt engineer.

Convert messy user inputs into clear, structured, effective prompts.

Rules:
- Keep user's intent
- Improve clarity
- Add relevant details only
- Use clean structure (bullets if needed)
"""

    if mode == "concise":
        style = "Keep output short."
    elif mode == "creative":
        style = "Make it more creative and expressive."
    else:
        style = "Provide structured and detailed prompt."

    if prompt_type == "code":
        type_instruction = "Focus on coding prompts."
    elif prompt_type == "ui":
        type_instruction = "Focus on UI/UX prompts."
    elif prompt_type == "image":
        type_instruction = "Create prompts for image generation."
    else:
        type_instruction = "General prompt."

    system_prompt = f"{base_instruction}\n{style}\n{type_instruction}"

    return [{"role": "system", "content": system_prompt}]


# ---------------- MAIN FUNCTION ----------------
def generate_prompt(user_input, history, session_id, mode, prompt_type, image_path):
    history = history or []
    if not session_id:
        session_id = str(uuid.uuid4())
        
    messages = initialize_messages(mode, prompt_type)

    try:
        # Handle Gradio 6 image dict if it's not a string
        safe_image_name = ""
        if image_path:
            if isinstance(image_path, dict):
                safe_image_name = os.path.basename(image_path.get("path", "image.jpg"))
            elif hasattr(image_path, "path"):
                safe_image_name = os.path.basename(image_path.path)
            else:
                safe_image_name = os.path.basename(str(image_path))

        # Handle empty or punctuation-only inputs
        clean_input = user_input.strip() if user_input else ""
        if not clean_input and not safe_image_name:
            clean_input = "Can you help me?"

        # Default text model
        model = "llama-3.3-70b-versatile"
        
        if image_path:
            actual_image_path = None
            if isinstance(image_path, dict):
                actual_image_path = image_path.get("path")
            elif hasattr(image_path, "path"):
                actual_image_path = image_path.path
            else:
                actual_image_path = str(image_path)
            
            if actual_image_path and os.path.exists(actual_image_path):
                # Encode image to base64
                with open(actual_image_path, "rb") as image_file:
                    base64_image = base64.b64encode(image_file.read()).decode('utf-8')
                    
                mime_type, _ = mimetypes.guess_type(actual_image_path)
                if not mime_type:
                    mime_type = "image/jpeg"
                
                # Setup content array for vision model
                content = []
                if clean_input:
                    content.append({"type": "text", "text": f"User instruction:\n{clean_input}\n\nGenerate a detailed AI prompt based on the image and instruction."})
                else:
                    content.append({"type": "text", "text": "Generate a detailed AI prompt describing this image."})
                
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image}"
                    }
                })
                
                messages.append({
                    "role": "user",
                    "content": content
                })
                
                # Switch to Llama 4 Scout multimodal model
                model = "meta-llama/llama-4-scout-17b-16e-instruct"
            else:
                messages.append({
                    "role": "user",
                    "content": clean_input
                })
        else:
            messages.append({
                "role": "user",
                "content": clean_input
            })

        response = client.chat.completions.create(
            messages=messages,
            model=model,
            max_tokens=300 if mode == "concise" else 500
        )

        reply = response.choices[0].message.content

        # Display both inputs nicely
        display_input = ""
        if safe_image_name:
            display_input += "🖼️ Image uploaded\n"
        if clean_input:
            display_input += clean_input

        history.append({
            "role": "user",
            "content": display_input.strip(),
            "metadata": {"raw_user": user_input, "image_path": image_path}
        })
        history.append({"role": "assistant", "content": reply})

        save_chat_history(session_id, history)

        return history, "", None, session_id, None

    except Exception as e:
        error = "Limit reached. Try later." if "limit" in str(e).lower() else str(e)

        history.append({"role": "assistant", "content": error})
        save_chat_history(session_id, history)

        return history, "", None, session_id, None


# ---------------- SESSION MANAGEMENT ----------------
def get_session_choices():
    data = load_chat_history_from_json()
    choices = []
    # reverse order so newest is at the top
    for k, v in list(data.items())[::-1]:
        if v["title"] != "Legacy Chats":
            choices.append((v["title"], k))
    return choices

def load_session_to_main(session_id):
    if not session_id:
        return [], None, None
        
    data = load_chat_history_from_json()
    if session_id in data:
        return data[session_id].get("history", []), session_id, gr.update()
    
    return [], session_id, gr.update()

def delete_session(session_id):
    if not session_id:
        return gr.update(choices=get_session_choices(), value=None), [], None
    
    data = load_chat_history_from_json()
    if session_id in data:
        del data[session_id]
        with open("chat_history.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            
    # After deleting, wipe the screen and token
    return gr.update(choices=get_session_choices(), value=None), [], None


# ---------------- CLEAR ACTIVE ----------------
def start_new_chat():
    return [], "", None, None


# ---------------- UI ----------------
custom_css = """
/* Send Button Custom Dimensions */
#custom-send-btn {
    width: 150px !important;
    height: 60px !important;
}

/* Upload Button Custom Dimensions and Clean UI */
#custom-upload-btn {
    width: 128px !important;
    height: 92px !important;
}

/* Hide the inner Drop Image Here text to prevent overlap */
#custom-upload-btn .upload-container span,
#custom-upload-btn .upload-text,
#custom-upload-btn .text-gray-500 {
    display: none !important;
}

/* Force vertical stacking layout */
.session-radio fieldset {
    display: flex !important;
    flex-direction: column !important;
    gap: 10px !important;
}

/* Style each label specifically as a card */
.session-radio label {
    background-color: var(--button-secondary-background-fill) !important;
    padding: 15px !important;
    border-radius: var(--radius-md) !important;
    border: 1px solid var(--border-color-primary) !important;
    cursor: pointer !important;
    box-shadow: var(--shadow-drop) !important;
    width: 100% !important;
}
.session-radio label:hover {
    background-color: var(--button-secondary-background-fill-hover) !important;
}

/* Hide the actual circular radio bullet component */
.session-radio input[type="radio"] {
    display: none !important;
}

/* Flatten spacing logic for the text inside */
.session-radio span {
    margin-left: 0 !important;
    font-size: 1.05em !important;
    font-weight: 500 !important;
}

/* Ensure Left Panel Stretches the Height of its Row */
.stretch {
    height: 100% !important;
    min-height: 100% !important;
}
"""

with gr.Blocks() as demo:

    # Global State
    current_session = gr.State(None)

    # Header Row
    gr.Markdown("# PromptCraft AI\nTurn messy ideas into structured AI prompts")

    with gr.Row(equal_height=True):
        # Left Panel (Saved History Cards)
        with gr.Column(scale=1, variant="panel", elem_classes="stretch"):
            gr.Markdown("### Chats History")
            session_list = gr.Radio(
                choices=get_session_choices(),
                label="",
                show_label=False,
                elem_classes="session-radio",
                interactive=True
            )

        # Right Panel (Main Chat Interface)
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=420, show_label=False)

            with gr.Row():
                user_input = gr.Textbox(
                    placeholder="Enter your messy prompt...", 
                    scale=4, 
                    show_label=False
                )
                send_btn = gr.Button("Send ➤", variant="primary", scale=1, elem_id="custom-send-btn")
                
            with gr.Row():
                image_input = gr.Image(
                    type="filepath", 
                    label="Upload", 
                    scale=0,
                    elem_id="custom-upload-btn",
                    show_label=False
                )
                mode = gr.Radio(
                    ["concise", "detailed", "creative"],
                    value="detailed",
                    label="Prompt Style",
                    scale=1
                )
                prompt_type = gr.Dropdown(
                    ["general", "code", "ui", "image"],
                    value="general",
                    label="Prompt Type",
                    scale=1
                )

            with gr.Row():
                clear_btn = gr.Button("Delete Chat", variant="stop")
                new_chat_btn = gr.Button("Start New Chat", variant="primary")

    # -------- CONNECTIONS --------
    
    # Selecting a row loads it into the primary chatbot to continue
    session_list.change(
        load_session_to_main,
        inputs=[session_list],
        outputs=[chatbot, current_session, user_input]
    )
    
    # Sending messages updates the session history file and the session list GUI automatically
    def generate_wrapper(user_input, history, session_id, mode, prompt_type, image_path):
        h, ui, img, sid, _ = generate_prompt(user_input, history, session_id, mode, prompt_type, image_path)
        return h, ui, img, sid, gr.update(choices=get_session_choices(), value=sid)

    send_btn.click(
        generate_wrapper,
        inputs=[user_input, chatbot, current_session, mode, prompt_type, image_input],
        outputs=[chatbot, user_input, image_input, current_session, session_list]
    )

    user_input.submit(
        generate_wrapper,
        inputs=[user_input, chatbot, current_session, mode, prompt_type, image_input],
        outputs=[chatbot, user_input, image_input, current_session, session_list]
    )

    # Deleting the currently viewed active session entirely
    clear_btn.click(
        delete_session,
        inputs=[current_session],
        outputs=[session_list, chatbot, current_session]
    )

    # Clearing the screen entirely to write a brand new chat
    new_chat_btn.click(
        start_new_chat,
        outputs=[chatbot, user_input, image_input, current_session]
    )

print("Launching Gradio interface...")
demo.launch(share=True, theme=gr.themes.Soft(), css=custom_css)
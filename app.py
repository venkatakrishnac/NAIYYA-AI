from flask import Flask, render_template, request, session
from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import markdown
import random
import base64
import os

load_dotenv(override=True)

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY     = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "").strip().strip('"').strip("'")
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "supersecretkey")

LANG_INSTRUCTIONS = {
    "Hindi":   "Respond in Hindi (हिंदी). Use simple, clear Hindi.",
    "Telugu":  "Respond in Telugu (తెలుగు). Use simple, clear Telugu.",
    "Tamil":   "Respond in Tamil (தமிழ்). Use simple, clear Tamil.",
    "Kannada": "Respond in Kannada (ಕನ್ನಡ). Use simple, clear Kannada.",
    "Bengali": "Respond in Bengali (বাংলা). Use simple, clear Bengali.",
    "English": "Respond in English.",
}

# ── System prompt ─────────────────────────────────────────────────────────────
try:
    from prompt import system_prompt
except ImportError:
    system_prompt = (
        "You are a helpful and expert Indian legal assistant. "
        "Provide accurate information about Indian laws, legal procedures, and regulations. "
        "Always cite relevant sections and acts when applicable."
    )

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY

# ── Chat model (Groq) ─────────────────────────────────────────────────────────
chatModel = ChatOpenAI(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    temperature=0.7,
    timeout=30,
    max_retries=2,
) if GROQ_API_KEY else None

# ── RAG setup (optional) ──────────────────────────────────────────────────────
retriever = None
if PINECONE_API_KEY:
    try:
        from src.helper import download_hugging_face_embeddings
        from langchain_pinecone import PineconeVectorStore
        os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
        docsearch = PineconeVectorStore.from_existing_index(
            index_name="law-chatbot",
            embedding=download_hugging_face_embeddings()
        )
        retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    except Exception as e:
        print(f"RAG disabled: {e}")

# ── Helpers ───────────────────────────────────────────────────────────────────
GREETINGS = ["hi", "hello", "hey", "namaste", "good morning", "good afternoon", "good evening"]
GREETING_REPLIES = [
    "Hello! 👋 I'm your Indian Legal Assistant. Ask me about any law, section, or procedure.",
    "Hi there! ⚖️ Ready to assist with your legal questions – just ask away.",
    "Namaste 🙏 I'm here to help you navigate Indian laws and legal processes.",
]
SMALL_TALK = {
    ("how are you", "how r you", "how are u"): "I'm fine – ready to help! Ask me about laws, sections, or legal procedures. ✅",
    ("who are you", "what are you"):            "I'm Nyaya, your Indian Legal Assistant. I explain laws and guide legal procedures. 📋",
    ("thank you", "thanks", "thx"):             "You're welcome! Ask anytime.",
    ("bye", "goodbye", "see you"):              "Goodbye! Come back if you need legal help.",
}

def get_small_talk_reply(text):
    for phrases, reply in SMALL_TALK.items():
        if any(p in text for p in phrases):
            return reply
    return None

def build_system_prompt(lang):
    lang_note = LANG_INSTRUCTIONS.get(lang, "Respond in English.")
    return (
        f"{system_prompt}\n\n"
        f"CRITICAL LANGUAGE RULE: You MUST respond ONLY in {lang}. "
        f"Do NOT use English unless {lang} is English. "
        f"{lang_note} This rule overrides everything else."
    )

def build_messages(history, user_input, lang):
    messages = [{"role": "system", "content": build_system_prompt(lang)}]
    for turn in history[-5:]:
        messages.append({"role": "user",      "content": turn["question"]})
        messages.append({"role": "assistant", "content": turn["answer"]})
    lang_tag = f" [Reply in {lang} only]" if lang != "English" else ""
    messages.append({"role": "user", "content": user_input + lang_tag})
    return messages

def extract_file_text(file):
    """Extract text content from uploaded files."""
    filename = file.filename.lower()
    if filename.endswith('.txt'):
        return file.read().decode('utf-8', errors='ignore')
    if filename.endswith('.pdf'):
        try:
            import PyPDF2, io
            reader = PyPDF2.PdfReader(io.BytesIO(file.read()))
            return "\n".join(p.extract_text() or "" for p in reader.pages)
        except Exception:
            return "[PDF attached — could not extract text. Please describe what you need help with.]"
    if filename.endswith(('.doc', '.docx')):
        try:
            import docx, io
            doc = docx.Document(io.BytesIO(file.read()))
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception:
            return "[Word document attached — could not extract text.]"
    return None

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    msg  = (request.form.get("msg") or "").strip()
    lang = request.form.get("lang", "English").strip()
    files = request.files.getlist("files")

    if not msg and not files:
        return "Please type your question or attach a file."

    if not chatModel:
        return "⚠️ Chatbot not initialized. Add GROQ_API_KEY to your .env file."

    text = msg.lower()

    # Greetings & small talk only in English mode — otherwise let LLM reply in chosen language
    if not files and lang == "English":
        if any(text.startswith(g) for g in GREETINGS):
            return random.choice(GREETING_REPLIES)
        reply = get_small_talk_reply(text)
        if reply:
            return reply

    # Build user message — include file content if present
    user_message = msg
    image_data = None

    for file in files:
        if file and file.filename:
            fname = file.filename.lower()
            # Handle images
            if any(fname.endswith(ext) for ext in ['.jpg','.jpeg','.png','.gif','.webp']):
                raw = file.read()
                image_data = {
                    "b64": base64.b64encode(raw).decode(),
                    "mime": file.content_type or "image/jpeg"
                }
                user_message += "\n[Image attached — please analyse it in the context of Indian law if relevant.]"
            else:
                # Extract text from docs
                extracted = extract_file_text(file)
                if extracted:
                    user_message += f"\n\n[Attached document — {file.filename}]:\n{extracted[:3000]}"

    history = session.get("chat_history", [])

    try:
        if retriever and not image_data:
            # RAG mode — prompt MUST include {context} for create_stuff_documents_chain
            prompt = ChatPromptTemplate.from_messages([
                ("system", build_system_prompt(lang) + "\n\nContext from legal documents:\n{context}"),
                ("human", "{input}")
            ])
            chain = create_retrieval_chain(
                retriever,
                create_stuff_documents_chain(chatModel, prompt)
            )
            answer = chain.invoke({"input": user_message}).get("answer", "")
        else:
            # Direct chat (with optional image)
            messages = build_messages(history, user_message, lang)

            if image_data:
                # Send image to model
                last = messages[-1]
                messages[-1] = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": last["content"]},
                        {"type": "image_url", "image_url": {
                            "url": f"data:{image_data['mime']};base64,{image_data['b64']}"
                        }}
                    ]
                }

            response = chatModel.invoke([(m["role"], m["content"]) for m in messages])
            answer = getattr(response, "content", str(response))

        history.append({"question": user_message[:200], "answer": answer})
        session["chat_history"] = history[-10:]
        return markdown.markdown(answer)

    except Exception as e:
        return f"⚠️ Error: {e}. Please try again."


if __name__ == "__main__":
    print(f"Chat model : {'Ready' if chatModel else 'NOT initialized — check GROQ_API_KEY'}")
    print(f"RAG        : {'Enabled' if retriever else 'Disabled (direct chat mode)'}")
    print(f"Access at  : http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)
import logging
import requests
import os
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    ContextTypes, filters
)

# ------------------------------------
# LOAD ENV VARIABLES
# ------------------------------------
load_dotenv()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
COLLECTION_NAME = "my_knowledge"

if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Please set TELEGRAM_BOT_TOKEN in your .env file!")
if not OPENROUTER_API_KEY:
    logging.warning("OPENROUTER_API_KEY not set! Will use local fallback only.")

# ------------------------------------
# LOGGING
# ------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------
# LOAD EMBEDDING MODEL + CHROMA
# ------------------------------------
logger.info("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

logger.info(f"Connecting to ChromaDB at: {CHROMA_DB_DIR}")
client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = client.get_or_create_collection(COLLECTION_NAME)

# ------------------------------------
# STRICT RETRIEVAL FUNCTION
# ------------------------------------
def search_knowledge(query: str):
    """Retrieve best-matching text chunks from ChromaDB."""
    query_emb = embedder.encode([query]).tolist()
    try:
        results = collection.query(
            query_embeddings=query_emb,
            n_results=3
        )
    except Exception as e:
        logger.error(f"Chroma query error: {e}")
        return None

    if not results["documents"] or len(results["documents"][0]) == 0:
        return None

    return "\n\n".join(results["documents"][0])

# ------------------------------------
# LLM REQUEST (STRICT RAG — NO HALLUCINATIONS)
# ------------------------------------
def ask_gpt_rag(query: str, context: str) -> str:
    """
    Send prompt to Llama 3.3 70B via OpenRouter.
    Fallback: return local chunk if API fails.
    """
    if not OPENROUTER_API_KEY:
        # No API key set, fallback immediately
        logger.info("No OpenRouter API key. Using local fallback.")
        return f"⚠️ OpenRouter API unavailable. Answer from stored knowledge:\n\n{context.splitlines()[0]}"

    prompt = f"""
You are a strictly factual bot.
Use ONLY the context below.
If the answer is not found in the context, reply exactly:
"I don't know based on the stored information."

### CONTEXT:
{context}

### QUESTION:
{query}

### ANSWER:
"""

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Telegram-RAG-Bot"
    }
    data = {
        "model": "meta-llama/llama-3.3-70b-instruct",
        "messages": [{"role": "user", "content": prompt}]
    }

    try:
        r = requests.post(url, json=data, headers=headers, timeout=30)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    except Exception as e:
        logger.warning(f"OpenRouter API failed: {e}")
        # Fallback: return top retrieved chunk
        return f"⚠️ OpenRouter API failed. Answer from stored knowledge:\n\n{context.splitlines()[0]}"

# ------------------------------------
# TELEGRAM HANDLERS
# ------------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hello! Send your question.\n\n"
        "I will ONLY answer using stored knowledge (strict RAG, no hallucinations)."
    )

async def reply(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_msg = update.message.text
    await update.message.reply_text("🔍 Searching stored information...")

    context_text = search_knowledge(user_msg)
    if context_text is None:
        await update.message.reply_text(
            "I don't know based on the stored information."
        )
        return

    await update.message.reply_text("🤖 Generating answer...")
    answer = ask_gpt_rag(user_msg, context_text)
    await update.message.reply_text(answer)

# ------------------------------------
# START BOT
# ------------------------------------
def main():
    logger.info("🤖 Starting Telegram RAG Bot...")

    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, reply))

    logger.info("✅ Bot is running. Strict RAG mode.")
    app.run_polling()

if __name__ == "__main__":
    main()

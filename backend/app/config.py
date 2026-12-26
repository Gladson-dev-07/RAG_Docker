import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env as soon as config is imported, before any OpenAI client is created
load_dotenv()

# Locally: <project>/data ; in Docker we'll set DATA_DIR=/data
DATA_DIR = Path(os.getenv("DATA_DIR", Path(__file__).resolve().parents[2] / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
COLLECTION_NAME = "documents"
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
import sys
from pathlib import Path

# Add src to Python path automatically
sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
load_dotenv()

from nvidia_rag.rag_server.server import app
from nvidia_rag.utils.env_utils import get_env_int, get_env_str

if __name__ == "__main__":
    import uvicorn

    host = get_env_str("BACKEND_HOST", "0.0.0.0")
    port = get_env_int("BACKEND_PORT", 8000)
    uvicorn.run("app:app", host=host, port=port, reload=True)

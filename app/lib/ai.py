from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# Lazy LLM initialization
_llm = None

def get_llm():
    """Get or create the LLM instance."""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=os.environ.get("NVIDIA_MODEL", "qwen/qwen3.5-397b-a17b"),
            temperature=0,
            base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            api_key=os.environ.get("NVIDIA_API_KEY"),
        )
    return _llm

# For backward compatibility, provide llm property that lazy-loads
class _LLMProxy:
    def __getattr__(self, name):
        return getattr(get_llm(), name)

llm = _LLMProxy()

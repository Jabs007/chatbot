from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

# /!\ Model: meta/llama-3.3-70b-instruct (via NVIDIA NIM)
# Llama 3.3 70B provides improved tool calling and reasoning
DEFAULT_LLM = os.environ.get(
    "NVIDIA_MODEL",
    "meta/llama-3.3-70b-instruct",  # Default to Llama 3.3 70B via NVIDIA NIM
)
# Lazy LLM initialization
_llm = None

def get_llm():
    """Get or create the LLM instance."""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=DEFAULT_LLM,
            temperature=0.3,  # Slightly higher for more detailed responses
            base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            api_key=os.environ.get("NVIDIA_API_KEY", os.environ.get("OPENAI_API_KEY")),
            # Reduce timeout to fail fast rather than hang
            timeout=int(os.environ.get("LLM_TIMEOUT", "60")),  # Increased timeout for thorough responses
            # Limit max tokens to speed up response
            max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "2048")),  # Increased for comprehensive answers
        )
    return _llm

# For backward compatibility, provide llm property that lazy-loads
class _LLMProxy:
    def __getattr__(self, name):
        return getattr(get_llm(), name)

llm = _LLMProxy()

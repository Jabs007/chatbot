from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatOpenAI(
    model=os.environ.get("OPENAI_MODEL", "qwen/qwen3.5-397b-a17b"),
    temperature=0,
    base_url=os.environ.get("OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1"),
)

import os
os.chdir(r'C:\Users\JABS\OneDrive\Documents\mzima ai\PHC_Chatbot-main')

from app.lib.ai import get_llm
from langchain_core.messages import HumanMessage

llm = get_llm()

# 1. Raw invoke (works?) 
try:
    print("--- Raw invoke ---")
    response = llm.invoke([HumanMessage(content="Say hello")])
    print("Raw response:", response.content)
except Exception as e:
    print("Raw invoke error:", type(e).__name__, e)

# 2. Invoke with empty tools bound
try:
    print("\n--- bind_tools([]) invoke ---")
    response = llm.bind_tools([]).invoke([HumanMessage(content="Say hello")])
    print("Bound tools response:", response.content)
except Exception as e:
    print("bind_tools error:", type(e).__name__, e)
    import traceback
    traceback.print_exc()

# 3. Invoke with a simple tool definition
try:
    print("\n--- bind_tools with dummy tool invoke ---")
    from langchain.tools import tool
    @tool
    def dummy_tool(query: str) -> str:
        """A dummy tool"""
        return "result"
    response = llm.bind_tools([dummy_tool]).invoke([HumanMessage(content="Say hello")])
    print("Dummy tool response:", response.content)
except Exception as e:
    print("Dummy tool error:", type(e).__name__, e)
    import traceback
    traceback.print_exc()

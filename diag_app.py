import os
os.chdir(r'C:\Users\JABS\OneDrive\Documents\mzima ai\PHC_Chatbot-main')

# Import and call exactly as the app does
from app.lib.ai import get_llm
from langchain_core.messages import HumanMessage

print("Attempting to invoke LLM...")
try:
    llm = get_llm()
    response = llm.invoke([HumanMessage(content="Say hello")])
    print("Response:", response.content)
except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", e)
    import traceback
    traceback.print_exc()

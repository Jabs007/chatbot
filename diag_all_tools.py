import os
os.chdir(r'C:\Users\JABS\OneDrive\Documents\mzima ai\PHC_Chatbot-main')

from app.lib.ai import get_llm
from app.lib.tools import all_tools
from langchain_core.messages import HumanMessage

llm = get_llm()
print(f"Number of tools: {len(all_tools)}")

# Try invoking with all_tools bound
try:
    print("\n--- invoke with all_tools bound ---")
    model = llm.bind_tools(all_tools)
    response = model.invoke([HumanMessage(content="What is the PHC performance score for Nakuru?")])
    print("Response type:", type(response))
    print("Response content:", response.content)
    print("Tool calls:", response.tool_calls if hasattr(response, 'tool_calls') else 'N/A')
except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", e)
    import traceback
    traceback.print_exc()

import os
os.chdir(r'C:\Users\JABS\OneDrive\Documents\mzima ai\PHC_Chatbot-main')

from app.lib.ai import llm  # import the proxy, as agent.py does
from app.lib.tools import all_tools
from langchain_core.messages import HumanMessage

print("Type of llm:", type(llm))
# bind_tools via proxy
try:
    model = llm.bind_tools(all_tools)
    print("Model bound successfully")
    response = model.invoke([HumanMessage(content="What is the PHC performance score for Nakuru?")])
    print("Response type:", type(response))
    print("Response content:", response.content)
    print("Tool calls:", response.tool_calls if hasattr(response, 'tool_calls') else 'N/A')
except Exception as e:
    print("Error type:", type(e).__name__)
    print("Error:", e)
    import traceback
    traceback.print_exc()

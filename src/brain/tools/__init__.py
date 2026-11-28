from langchain_core.utils.function_calling import convert_to_openai_tool

from src.brain.tools.web_search import web_search
from src.brain.tools.email import send_email
from src.brain.tools.telegram import send_telegram

tools = [web_search, send_email, send_telegram]

def get_tool_definitions():
    return [convert_to_openai_tool(t) for t in tools]
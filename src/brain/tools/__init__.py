from src.brain.tools.web_search import web_search
from src.brain.tools.email import send_email
from src.brain.tools.telegram import send_telegram

tools = [
    web_search,
    send_email,
    send_telegram
]

def get_tool_definitions():

    definitions = []

    for tool in tools:
        definitions.append({
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.args_schema.model_json_schema()
        })

    return definitions

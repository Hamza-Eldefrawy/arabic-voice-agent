import json
import time
from src.brain.tools.human_escal import escalate_to_human_now
from openai import OpenAI
from src.brain.tools import tools, get_tool_definitions

FILLER = "تمام، لحظة واحدة. "
PENDING_TOOLS = {"send_email", "send_telegram"}

class LLM:

    def __init__(self, settings):
        self.client = OpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_api_base,
            timeout=settings.brain.timeout,
            max_retries=1,
        )

        self.model = settings.openai_model
        self.max_tokens = settings.brain.max_tokens
        self.max_tool_rounds = settings.brain.max_tool_rounds

        self.available_tools = {t.name: t for t in tools}
        self.tool_definitions = get_tool_definitions()

        # Temporarily store an action in RAM
        self.pending_action = None

    def _run_tool(self, name, args_json):

        tool = self.available_tools.get(name)

        if tool is None:
            return "Unknown tool."

        try:
            args = json.loads(args_json or "{}")

            if not isinstance(args, dict):
                return "Invalid tool arguments."

            result = str(tool.invoke(args))

            # Keep prepared Email/Telegram action in RAM
            if (
                name in PENDING_TOOLS
                and result.startswith(
                    ("EMAIL_PENDING:", "TELEGRAM_PENDING:")
                )
            ):
                self.pending_action = {
                    "tool_name": name,
                    "arguments": args
                }

                print(f"[llm] pending action stored in RAM: {name}")

            return result

        except Exception as e:
            print(f"[llm] tool '{name}' failed: {type(e).__name__}")
            return "Tool execution failed."

    def stream_response(self, messages):
        """Stream the LLM response and execute tools."""

        # Clear any action left from a previous request
        self.pending_action = None
        messages = list(messages)

        t0 = time.perf_counter()
        first = True

        for round_number in range(self.max_tool_rounds + 1):

            kwargs = dict(
                model=self.model,
                messages=messages,
                max_completion_tokens=self.max_tokens,
                stream=True,
            )

            if round_number < self.max_tool_rounds:
                kwargs["tools"] = self.tool_definitions

            calls = {}
            round_text = ""

            for event in self.client.chat.completions.create(**kwargs):

                if not event.choices:
                    continue

                delta = event.choices[0].delta

                if delta.content:
                    if first:
                        print(
                            f"[llm] first token: "
                            f"{time.perf_counter() - t0:.2f}s"
                        )
                        first = False

                    round_text += delta.content
                    yield delta.content

                for tc in delta.tool_calls or []:

                    c = calls.setdefault(
                        tc.index,
                        {"id": "", "name": "", "args": ""}
                    )

                    if tc.id:
                        c["id"] = tc.id

                    if tc.function:
                        if tc.function.name:
                            c["name"] = tc.function.name

                        if tc.function.arguments:
                            c["args"] += tc.function.arguments

            if not calls:
                if not round_text:
                    yield "عذراً، لم أتمكن من الحصول على رد."
                return

            if round_number >= self.max_tool_rounds:
                yield "عذراً، وصلت إلى الحد الأقصى من خطوات تنفيذ الأدوات."
                return

            if not round_text:
                yield FILLER

            if any(not c["id"] or not c["name"] for c in calls.values()):
                yield "عذراً، لم أتمكن من تنفيذ الطلب."
                return

            messages.append({
                "role": "assistant",
                "content": round_text or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": c["args"]
                        }
                    }
                    for c in calls.values()
                ],
            })

            for c in calls.values():

                result = self._run_tool(
                    c["name"],
                    c["args"]
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": c["id"],
                    "content": result,
                })

    def generate_response(self, messages):
        """Non-streaming version, handy for tests."""

        return "".join(
            self.stream_response(messages)
        )

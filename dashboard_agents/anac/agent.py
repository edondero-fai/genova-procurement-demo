"""GPT-6 Luna tools for changing the Appalti ANAC dashboard."""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import Literal

from openai import OpenAI
from pydantic import ValidationError

from anac_queries import Aggregate, AggregateQuery, AnacData, QueryError, Scope, ToolInput
from procurement_network import NetworkSelection

from .tools import Layout, TOOLS, TOOL_MODELS, execute_tool
from .usage import TurnUsage

MODEL = "gpt-6-luna"
MAX_CALLS = 8
TURN_SECONDS = 30
GUIDE = Path(__file__).with_name("prompts") / "dashboard_assistant.md"


class TurnEnd(ToolInput):
    status: Literal["done", "clarify"]
    message: str | None


def run_turn(
    client: OpenAI, prompt: str, data: AnacData, scope: Scope, current: Layout, usage: TurnUsage,
    selection: NetworkSelection | None = None, periods: Sequence[tuple[int, int]] = (),
    *, on_tool_call: Callable[[str], None] | None = None,
) -> tuple[Layout, str]:
    deadline = monotonic() + TURN_SECONDS
    instructions = GUIDE.read_text(encoding="utf-8")
    items = [{"role": "user", "content": json.dumps({
        "request": prompt, "layout": current.context(selection), "active_sidebar_dimensions": list(scope),
    }, ensure_ascii=False)}]
    staged = replace(current, charts=current.charts.copy())
    queries: dict[str, tuple[AggregateQuery, Aggregate]] = {}
    errors: dict[str, str] = {}
    for call_number in range(MAX_CALLS + 1):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        usage.calls += 1
        raw_response = client.responses.with_raw_response.parse(
            model=MODEL, input=items, instructions=instructions, tools=TOOLS, text_format=TurnEnd,
            reasoning={"effort": "none"}, max_output_tokens=600, parallel_tool_calls=False,
            store=False, timeout=remaining,
        )
        # Usage is available even when the structured assistant output fails validation.
        try:
            payload = raw_response.http_response.json()
        except ValueError:
            raise QueryError("L’assistente non ha restituito una risposta valida.") from None
        if not isinstance(payload, dict):
            raise QueryError("L’assistente non ha restituito una risposta valida.")
        usage.add(payload.get("usage"))
        response = raw_response.parse()
        if response.status != "completed":
            raise QueryError("L’assistente non ha completato la richiesta. Riprova con una richiesta più breve.")
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            end = response.output_parsed
            if end is None:
                raise QueryError("L’assistente non ha restituito una risposta valida.")
            if end.status == "clarify":
                clarification = (end.message or "").strip()[:500]
                return current, clarification or next(iter(errors.values()), "Specifica la vista che vuoi ottenere.")
            if errors:
                return current, next(iter(errors.values()))
            if staged == current:
                return current, "La vista corrisponde già alla richiesta." if staged.last_edited else "Nessuna vista aggiornata."
            return staged, "Vista aggiornata."
        if call_number == MAX_CALLS:
            break
        if len(calls) != 1 or calls[0].name not in TOOL_MODELS:
            raise QueryError("L’assistente ha restituito una richiesta di strumento non valida.")

        call = calls[0]
        if on_tool_call is not None:
            on_tool_call(call.name)
        try:
            tool_result = execute_tool(
                call.name, call.arguments, call_number + 1, data, scope, staged, queries, selection, periods,
            )
            errors.pop(call.name, None)
        except (ValidationError, QueryError) as error:
            message = str(error) if isinstance(error, QueryError) else "I parametri dello strumento non sono validi."
            errors[call.name] = message
            tool_result = {"status": "error", "message": message}
        items.extend(response.output)
        items.append({"type": "function_call_output", "call_id": call.call_id,
                      "output": json.dumps(tool_result, ensure_ascii=False)})

    raise QueryError("La richiesta ha superato il limite di tempo o di operazioni. Prova con una modifica più piccola.")

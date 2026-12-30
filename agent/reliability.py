import json
from dataclasses import dataclass, field
from functools import partial
from types import SimpleNamespace as Item

from openai import APIError

from agent.core import Agent
from agent.evidence import EvidencePool
from llm.client import LLMClient
from llm.embedding_client import EmbeddingClient
from retrieval.context_builder import build_context
from retrieval.rag_pipeline import INSUFFICIENT, RULES, WITHHELD, Draft, render
from tools.definition import ToolDefinition
from tools.evidence_tool import EvidenceArgs
from tools.registry import ToolRegistry


@dataclass
class Report:
    stop: str = ""
    status: str = ""
    text: str = ""
    calls: int = 0
    tokens: int = 0
    points: int = 0
    trace: list[str] = field(default_factory=list)


class StopSearch(Exception):
    pass


class AbortRun(Exception):
    pass


def run(client, make_search, question, *, patience=2, max_tools=4,
        max_calls=10, max_tokens=20000, max_points=40000, budget=28):
    limits = (patience, max_tools, max_calls, max_tokens, max_points, budget)
    if any(type(n) is not int or n < 0 for n in limits) or not min(patience, max_tools):
        raise ValueError("Invalid limits")
    r = Report()
    attempts = stale = 0

    def abort(reason):
        r.stop = r.stop or reason
        r.status = reason
        raise AbortRun

    def request(kind, fn, **kwargs):
        # Check before every SDK call, including indexing and writing.
        if kind == "embed" and isinstance(kwargs["input"], list):
            kind = "index"
        for used, cap, reason in ((r.calls, max_calls, "call_limit"),
                                  (r.tokens, max_tokens, "token_limit"),
                                  (r.points, max_points, "point_limit")):
            if used >= cap:
                r.trace.append(f"{kind}:blocked")
                abort(reason)
        r.calls += 1
        try:
            response = fn(**kwargs)
        except (APIError, TimeoutError, ConnectionError):
            r.trace.append(f"{kind}:error")
            abort("api_error")
        usage = getattr(response, "usage", None)
        if getattr(usage, "total_tokens", None) is None:
            r.trace.append(f"{kind}:unknown")
            abort("usage_missing")
        r.tokens += usage.total_tokens
        # Example rates: input and embedding 1, output 4.
        r.points += usage.total_tokens + 3 * getattr(usage, "output_tokens", 0)
        r.trace.append(f"{kind}:{usage.total_tokens}")
        return response

    def on_tool(call, result):
        nonlocal attempts, stale
        body = json.loads(result["output"])
        if not body["success"]:
            code = r.status or body["error"]["code"]
            r.trace.append(f"{call.call_id}:{code}")
            # ToolExecutor wraps exceptions from the embedding client.
            abort(r.status or "tool_error")
        added = len(body["data"]["new"])
        r.trace.append(f"{call.call_id}:+{added}")
        attempts += 1
        stale = 0 if added else stale + 1
        if stale >= patience or attempts >= max_tools:
            r.stop = "no_progress" if stale >= patience else "tool_limit"
            raise StopSearch

    if not budget:
        return Report("zero_budget", "insufficient", INSUFFICIENT)
    sdk = Item(
        responses=Item(create=partial(request, "plan", client.responses.create),
                       parse=partial(request, "write", client.responses.parse)),
        embeddings=Item(create=partial(request, "embed", client.embeddings.create)),
    )
    try:
        pool = EvidencePool(make_search(EmbeddingClient(client=sdk)))
        tools = ToolRegistry()
        tools.register(ToolDefinition(
            name="collect_evidence", args_schema=EvidenceArgs, handler=pool.lookup,
            description="Search local documents. Return ranked IDs and new passages.",
        ))
        planner = Agent(sdk, tools, max_iterations=max_tools + 1)
        try:
            planner.run("Collect evidence. Reply DONE when ready.\n" + question,
                        on_tool=on_tool)
            r.stop = "planner_done"
        except StopSearch:
            pass
        except RuntimeError:
            abort("planner_error")

        ctx = build_context(pool.ranked(), budget=budget)
        r.trace.append(f"context:{ctx.tokens}")
        if not ctx.sources:
            r.status, r.text = "insufficient", INSUFFICIENT
            return r
        prompt = json.dumps({"question": question, "evidence": ctx.text})
        try:
            draft = LLMClient(client=sdk).generate_structured(
                prompt=prompt, schema=Draft, instructions=RULES
            )
        except (ValueError, RuntimeError):
            abort("writer_error")
        r.text = render(draft, ctx)
        r.status = "withheld" if r.text == WITHHELD else draft.status
    except AbortRun:
        pass
    return r
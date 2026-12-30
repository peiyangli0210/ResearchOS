import json
from collections import Counter
from dataclasses import asdict

import tiktoken

from agent.core import Agent
from retrieval.chunk_search import ChunkHit
from retrieval.context_builder import build_context
from retrieval.rag_pipeline import INSUFFICIENT, RULES, Draft, render
from tools.definition import ToolDefinition
from tools.evidence_tool import EvidenceArgs
from tools.registry import ToolRegistry


class EvidencePool:
    def __init__(self, search):
        self.search = search
        self.chunks = {}  # chunk_id -> original Chunk
        self.runs = {}    # query -> ordered {chunk_id: cosine}

    def lookup(self, query, limit):
        previous = self.runs.get(query, {})
        if len(previous) >= limit:
            return {"ids": list(previous)[:limit], "new": []}

        fresh, ranks = {}, {}
        for chunk, score in self.search.retrieve(query, limit=limit):
            cid = chunk.chunk_id
            old = self.chunks.get(cid, fresh.get(cid))
            if old is not None and old != chunk:
                raise ValueError(f"Conflicting chunk: {cid}")
            if old is None:
                fresh[cid] = chunk
            ranks.setdefault(cid, score)

        # A larger limit replaces the same query's ranking.
        self.chunks.update(fresh)
        self.runs[query] = ranks
        return {"ids": list(ranks), "new": [asdict(c) for c in fresh.values()]}

    def ranked(self):
        scores = Counter()
        for run in self.runs.values():
            for rank, cid in enumerate(run, 1):
                scores[cid] += 1 / (60 + rank)
        return [ChunkHit(self.chunks[cid], score)
                for cid, score in scores.most_common()]


def check_tool(call, result):
    body = json.loads(result["output"])
    if not body["success"]:
        raise RuntimeError(body["error"]["code"])


def answer(rag, question, *, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("Invalid evidence budget")
    pool = EvidencePool(rag.search)
    llm = rag.llm
    tools = ToolRegistry()
    tools.register(ToolDefinition(
        name="collect_evidence",
        description="Search the local documents. Return ranked IDs and only new passages.",
        args_schema=EvidenceArgs,
        handler=pool.lookup,
    ))
    if budget:
        planner = Agent(llm.client, tools, llm.model, max_iterations=4)
        planner.run(
            "Collect evidence only. Search the full question and then its parts. "
            "Use limit=2, at most three searches, then reply DONE.\n" + question,
            on_tool=check_tool,
        )

    # Give the writer only the final numbered context.
    ctx = build_context(pool.ranked(), budget=budget,
                        encoding=tiktoken.encoding_for_model(llm.model).name)
    if not ctx.sources:
        return pool, ctx, INSUFFICIENT
    prompt = json.dumps({"question": question, "evidence": ctx.text}, ensure_ascii=False)
    draft = llm.generate_structured(prompt=prompt, schema=Draft, instructions=RULES)
    return pool, ctx, render(draft, ctx)
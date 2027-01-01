from contextlib import redirect_stdout
from io import StringIO

from agent.reliability import run
from reliability_demo import BACKUP, CHAT, QUESTION, SOURCES, build_retriever, offline


def make_search(encoder):
    return build_retriever(SOURCES, encoder, size=12)


if __name__ == "__main__":
    scenarios = {
        "repeat": [BACKUP] * 8,
        "recover": [BACKUP, BACKUP, CHAT],
    }
    for name, queries in scenarios.items():
        for patience in (1, 2):
            # Reset the scripted planner and hide per-request logs.
            with redirect_stdout(StringIO()):
                r = run(offline(queries), make_search, QUESTION, patience=patience)
            print(name, patience, r.stop, r.status, r.calls, r.tokens)
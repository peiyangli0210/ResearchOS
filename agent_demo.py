from dotenv import load_dotenv
from openai import OpenAI

from agent.core import Agent
from tools.research_registry import build_research_registry


def main() -> None:
    """
    Initialize dependencies and execute a research task.

    This function serves as the application entry point.
    """

    # Load environment variables.
    load_dotenv()

    # Initialize the external model API client.
    client = OpenAI(
        timeout=60.0,
        max_retries=0
    )

    # Construct the research tool registry.
    registry = build_research_registry()

    # Inject dependencies into the agent.
    agent = Agent(
        client=client,
        registry=registry,
        max_iterations=5
    )

    # Define an observation-dependent research task.
    prompt = (
        "Search for three papers about Agent Memory. "
        "If fewer than three are found, "
        "search for Agent Planning instead. "
        "Report the actual results without inventing papers."
    )

    # Execute the agent task.
    answer = agent.run(prompt)

    print("\n[Final Answer]")
    print(answer)


if __name__ == "__main__":
    main()
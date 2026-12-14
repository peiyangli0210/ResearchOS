from dotenv import load_dotenv

from llm.client import LLMClient
from schemas.paper import PaperResult


def main() -> None:
    """
    Run the ResearchOS LLM integration demo.
    """

    # Load environment variables before initializing the SDK.
    load_dotenv()

    # Initialize the application-level LLM client.
    llm = LLMClient()

    # Define a synthetic paper excerpt for testing.
    paper_text = """
    Title: Adaptive Agent Scheduling

    We propose a reinforcement learning approach
    for scheduling multiple AI agents.

    Our method achieves 92% accuracy on Benchmark A.
    """

    # Define the extraction requirements.
    instructions = """
    Extract information from the provided paper.
    Return null for missing information.
    Represent accuracy as a number between 0 and 1.
    Do not invent information.
    """

    # Generate a typed paper extraction result.
    result = llm.generate_structured(
        prompt=paper_text,
        schema=PaperResult,
        instructions=instructions,
        effort="low"
    )

    # Print the validated business object.
    print(result.model_dump_json(indent=2))


# Run main only when this file is executed directly.
if __name__ == "__main__":
    main()
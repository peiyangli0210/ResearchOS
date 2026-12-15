def get_paper_count(topic: str) -> int:
    """
    Retrieve the paper count for a research topic.

    Args:
        topic: Research topic to look up.

    Returns:
        Paper count from the mock database.
    """

    database = {
        "LLM": 120,
        "Agent": 85,
        "RAG": 60
    }

    return database.get(topic, 0)


def search_papers(query: str, limit: int) -> list[str]:
    """
    Search a mock collection of research papers.

    Args:
        query: Search query.
        limit: Maximum number of matching results.

    Returns:
        A list of matching mock paper titles.
    """

    papers = [
        "LLM Agent Planning",
        "Agent Memory Management",
        "RAG Evaluation",
        "Multi-Agent Collaboration"
    ]

    # Filter paper titles using case-insensitive matching.
    matches = [
        paper
        for paper in papers
        if query.lower() in paper.lower()
    ]

    return matches[:limit]
from pydantic import BaseModel


class PaperResult(BaseModel):
    """Define the data contract for paper extraction."""

    title: str
    method: str
    accuracy: float
    dataset: str


# Create and validate a PaperResult object.
paper = PaperResult(
    title="Adaptive Agent Scheduling",
    method="Reinforcement Learning",
    accuracy=0.92,
    dataset="Benchmark A"
)

# Access individual fields.
print(paper.title)
print(paper.accuracy)

# Convert the object into a Python dictionary.
print(paper.model_dump())

# Serialize the object into a JSON string.
print(paper.model_dump_json(indent=2))
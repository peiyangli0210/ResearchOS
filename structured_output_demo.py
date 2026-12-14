from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

# Load environment variables.
load_dotenv()

# Initialize the OpenAI API client.
client = OpenAI()


class PaperResult(BaseModel):
    """Define the expected research extraction output."""

    title: str
    method: str

    # Allow null when the source does not report accuracy.
    accuracy: float | None

    # Allow null when the dataset is not specified.
    dataset: str | None


# Define a synthetic paper excerpt for testing.
paper_text = """
Title: Adaptive Agent Scheduling

We propose a reinforcement learning approach
for scheduling multiple AI agents.

Our method achieves 92% accuracy
on Benchmark A.
"""

# Define application instructions and source data.
messages = [
    {
        "role": "developer",
        "content": (
            "Extract research information from the source. "
            "Represent accuracy as a number between 0 and 1. "
            "Return null for missing accuracy or dataset. "
            "Do not invent missing information."
        )
    },
    {
        "role": "user",
        "content": paper_text
    }
]

# Generate a structured response.
# Input: model, messages, and Pydantic class.
# Output: a parsed API response.
response = client.responses.parse(
    model="gpt-5.4-mini",
    input=messages,
    # use pydantic class for defining output format
    text_format=PaperResult
)

# Check whether a usable structured result exists.
if (
    response.status != "completed"
    or response.output_parsed is None
):
    raise RuntimeError("Structured extraction failed")

# Retrieve the validated Pydantic object.
paper = response.output_parsed

# Access individual fields directly.
print("Title:", paper.title)
print("Method:", paper.method)
print("Accuracy:", paper.accuracy)
print("Dataset:", paper.dataset)

# Serialize the extracted result into JSON.
print(paper.model_dump_json(indent=2))
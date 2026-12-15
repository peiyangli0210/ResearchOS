import json

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()
client = OpenAI(max_retries=0)

MODEL = "gpt-5.4-mini"


# ==========================================
# Step 1: Implement the local function
# ==========================================

def get_paper_count(topic: str) -> int:
    """
    Retrieve the number of papers for a topic.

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


# ==========================================
# Step 2: Define the tool interface
# ==========================================

tools = [
    {
        "type": "function",
        "name": "get_paper_count",
        "description": "Get paper count from the database.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string"
                }
            },
            "required": ["topic"],
            "additionalProperties": False
        },
        "strict": True
    }
]


# ==========================================
# Step 3: Prepare conversation history
# ==========================================

messages = [
    {
        "role": "developer",
        "content": (
            "Use the provided tool for database questions. "
            "Do not invent database records."
        )
    },
    {
        "role": "user",
        "content": (
            "How many papers about RAG "
            "are in our database?"
        )
    }
]


# ==========================================
# Step 4: First remote API request
# ==========================================

response = client.responses.create(
    model=MODEL,
    input=messages,
    tools=tools,
    tool_choice="auto",
    parallel_tool_calls=False,
    reasoning={"effort": "low"},
    max_output_tokens=2048,
    store=False
)

if response.status != "completed":
    raise RuntimeError("Incomplete model response")

# Preserve reasoning items and function calls.
messages.extend(response.output)

tool_called = False


# ==========================================
# Step 5: Execute local functions
# ==========================================

for item in response.output:

    if item.type != "function_call":
        continue

    # Only allow explicitly supported functions.
    if item.name != "get_paper_count":
        raise ValueError("Unknown tool")

    # Deserialize the function arguments.
    args = json.loads(item.arguments)

    # Validate the arguments locally.
    if (
        not isinstance(args, dict)
        or set(args) != {"topic"}
        or not isinstance(args["topic"], str)
    ):
        raise ValueError("Invalid tool arguments")

    print("[LLM] Requested:", item.name)
    print("[LLM] Arguments:", args)

    # Execute the actual local Python function.
    result = get_paper_count(**args)

    print("[LOCAL] Result:", result)

    # Append the result to conversation history.
    messages.append({
        "type": "function_call_output",
        "call_id": item.call_id,
        "output": json.dumps(result)
    })

    tool_called = True


# ==========================================
# Step 6: Second remote API request
# ==========================================

if tool_called:
    final_response = client.responses.create(
        model=MODEL,
        input=messages,
        tools=tools,
        tool_choice="none",
        reasoning={"effort": "low"},
        max_output_tokens=2048,
        store=False
    )
else:
    final_response = response

# Validate the final response before reading it.
if final_response.status != "completed":
    raise RuntimeError("Final response is incomplete")

if not final_response.output_text:
    raise RuntimeError("No final text returned")

print("[LLM] Final answer:", final_response.output_text)
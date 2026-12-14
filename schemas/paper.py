from pydantic import BaseModel


class PaperResult(BaseModel):
    """Represent extracted information from a paper."""

    title: str

    # Research method described in the source.
    method: str | None

    # Reported accuracy as a fraction between 0 and 1.
    accuracy: float | None

    # Dataset used in the experiment.
    dataset: str | None
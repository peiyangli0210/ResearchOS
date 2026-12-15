from pydantic import BaseModel, ConfigDict, Field


class PaperCountArgs(BaseModel):
    """Define and validate paper count arguments."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    topic: str = Field(
        description="Research topic to look up."
    )


class SearchPapersArgs(BaseModel):
    """Define and validate paper search arguments."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    query: str = Field(
        description="Research search query."
    )

    limit: int = Field(
        ge=1,
        le=20,
        description="Maximum number of matching papers."
    )
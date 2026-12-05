"""Base class for validated data contracts."""

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    """Strict, whitespace-trimmed pydantic model used for every persisted contract."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

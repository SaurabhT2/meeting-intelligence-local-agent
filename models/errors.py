"""Exceptions shared across layers."""


class ProcessingError(RuntimeError):
    """A job failed with a stable error code the queue can store and surface."""

    def __init__(self, code: str, retryable: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable


class JobLeaseLost(RuntimeError):
    """The worker no longer owns the job's lease (expired or re-claimed)."""

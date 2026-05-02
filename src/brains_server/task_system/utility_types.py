"""Extra type annotations for the task system."""

from typing import ParamSpec, Protocol, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class NamedCallable(Protocol[P, R]):  # pyright: ignore[reportInvalidTypeVarUse]
    """A callable with a __name__ attribute."""

    #: The name of the callable.
    __name__: str
    #: The qualified name of the callable.
    __qualname__: str

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...

"""Framework package internals.

Public framework APIs are defined in `starVLA.model.framework.base_framework`.
"""

__all__ = ["FRAMEWORK_REGISTRY"]


def __getattr__(name: str):
    """Load heavy framework registry dependencies only when requested."""

    if name == "FRAMEWORK_REGISTRY":
        from starVLA.model.tools import FRAMEWORK_REGISTRY

        return FRAMEWORK_REGISTRY
    raise AttributeError(name)

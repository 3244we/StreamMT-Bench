import os

__version__ = "0.0.142"

# Optional: path to a real langchain==0.0.142 package directory. Submodules that this
# minimal shim does not provide are then looked up there. Not needed by the runners.
_REAL_LANGCHAIN_DIR = os.environ.get("STREAMMT_REAL_LANGCHAIN_DIR", "")

if _REAL_LANGCHAIN_DIR and os.path.isdir(_REAL_LANGCHAIN_DIR) and _REAL_LANGCHAIN_DIR not in __path__:
    __path__.append(_REAL_LANGCHAIN_DIR)

__all__ = []

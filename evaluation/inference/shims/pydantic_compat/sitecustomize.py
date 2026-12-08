"""Compatibility for old pydantic-v1 callers running on pydantic v2.

Some legacy LangChain modules still use ``@root_validator()`` without
``skip_on_failure=True``. Pydantic v2 rejects that at import time, while vLLM
requires pydantic v2 APIs such as ``field_validator``. Keep pydantic v2 active
and only relax the legacy decorator default.
"""

from __future__ import annotations


def _patch_root_validator() -> None:
    try:
        import pydantic
        from pydantic.deprecated import class_validators
    except Exception:
        return

    original = class_validators.root_validator

    def root_validator(*__args, **__kwargs):
        if not __kwargs.get("pre", False) and "skip_on_failure" not in __kwargs:
            __kwargs["skip_on_failure"] = True
        return original(*__args, **__kwargs)

    class_validators.root_validator = root_validator
    pydantic.root_validator = root_validator


_patch_root_validator()

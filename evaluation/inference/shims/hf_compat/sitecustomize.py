import os

try:
    import huggingface_hub as _hf
except Exception:
    _hf = None


if _hf is not None:
    if not hasattr(_hf, "HfFolder"):
        class HfFolder:
            @staticmethod
            def path_token():
                return os.path.expanduser("~/.huggingface/token")

            @staticmethod
            def get_token():
                getter = getattr(_hf, "get_token", None)
                if getter is not None:
                    return getter()
                token_path = HfFolder.path_token()
                if os.path.exists(token_path):
                    with open(token_path, "r", encoding="utf-8") as f:
                        return f.read().strip() or None
                return None

            @staticmethod
            def save_token(token):
                token_path = HfFolder.path_token()
                os.makedirs(os.path.dirname(token_path), exist_ok=True)
                with open(token_path, "w", encoding="utf-8") as f:
                    f.write(token)

            @staticmethod
            def delete_token():
                token_path = HfFolder.path_token()
                if os.path.exists(token_path):
                    os.remove(token_path)

        _hf.HfFolder = HfFolder

    if not hasattr(_hf, "cached_download"):
        def cached_download(*args, **kwargs):
            raise NotImplementedError(
                "cached_download is not available in this huggingface_hub version. "
                "Use local model paths or hf_hub_download instead."
            )

        _hf.cached_download = cached_download

    if not hasattr(_hf, "Repository"):
        class Repository:
            def __init__(self, *args, **kwargs):
                raise NotImplementedError(
                    "Repository is not available in this huggingface_hub version."
                )

        _hf.Repository = Repository

try:
    import transformers.modeling_utils as _mu
    import transformers.pytorch_utils as _pu
    import transformers.utils.import_utils as _iu
except Exception:
    _mu = None
    _pu = None
    _iu = None


if _mu is not None and _pu is not None:
    for _name in (
        "apply_chunking_to_forward",
        "find_pruneable_heads_and_indices",
        "prune_linear_layer",
    ):
        if not hasattr(_mu, _name) and hasattr(_pu, _name):
            setattr(_mu, _name, getattr(_pu, _name))


if _iu is not None:
    _iu.is_causal_conv1d_available = lambda: False

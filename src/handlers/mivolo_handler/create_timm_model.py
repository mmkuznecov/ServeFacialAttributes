"""Register the local architectures, delegate construction to timm."""

import os

import timm
from timm.models import load_state_dict

if os.environ.get("TS_IS_RUNNING"):
    import mivolo_model  # noqa: F401
else:
    from . import mivolo_model  # noqa: F401


def create_model(model_name, checkpoint_path="", filter_keys=(), **kwargs):
    model = timm.create_model(model_name, **kwargs)
    if checkpoint_path:
        state = load_state_dict(checkpoint_path, use_ema=True)
        state = {
            key: value
            for key, value in state.items()
            if not any(key.startswith(prefix) for prefix in filter_keys)
        }
        model.load_state_dict(state)
    return model

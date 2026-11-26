"""
Video generation backends (no Streamlit code in here, so it is easy to test).

1. generate_with_space()    -> FREE. Calls a public Hugging Face Space (ZeroGPU) through gradio_client.
                              It auto-discovers the Space's API, so most text-to-video Spaces work.
2. generate_with_provider() -> Hugging Face Inference Providers (fal-ai, replicate, ...). Needs credits.
"""

import time

VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv")


# --------------------------------------------------------------------------
# Helpers for talking to an arbitrary Gradio Space
# --------------------------------------------------------------------------
def _pname(param: dict) -> str:
    return (param.get("parameter_name") or param.get("label") or "").lower()


def find_video_path(obj):
    """Search any gradio result (str / dict / list / tuple) for a video file path."""
    if isinstance(obj, str):
        return obj if obj.lower().endswith(VIDEO_EXTS) else None
    if isinstance(obj, dict):
        for key in ("video", "path", "value", "name", "url"):
            if key in obj:
                found = find_video_path(obj[key])
                if found:
                    return found
        for value in obj.values():
            found = find_video_path(value)
            if found:
                return found
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            found = find_video_path(item)
            if found:
                return found
    return None


def build_kwargs(params, prompt, negative, seed, duration):
    """
    Map our inputs onto an endpoint's parameters by name.
    Everything we don't recognise keeps the Space's own default value.
    Returns (kwargs, unfillable_count).
    """
    kwargs, unfillable = {}, 0
    for p in params:
        pn = _pname(p)
        key = p.get("parameter_name") or p.get("label")
        has_default = p.get("parameter_has_default", False)

        if "negative" in pn:
            kwargs[key] = negative
        elif "enhance" in pn:
            if not has_default:
                unfillable += 1
            continue
        elif "prompt" in pn or pn in ("text", "description"):
            kwargs[key] = prompt
        elif "randomize" in pn:
            kwargs[key] = False  # we send our own seed
        elif "seed" in pn:
            kwargs[key] = int(seed)
        elif "duration" in pn:
            kwargs[key] = duration
        elif has_default:
            continue  # use the Space default
        else:
            unfillable += 1
    return kwargs, unfillable


def pick_endpoint(info: dict, prompt="x", negative="", seed=0, duration=3):
    """Choose the most likely 'generate video' endpoint from client.view_api() output."""
    best = None  # (score, name, kwargs)
    for name, ep in (info.get("named_endpoints") or {}).items():
        params = ep.get("parameters", [])
        has_prompt = any(
            ("prompt" in _pname(p) and "negative" not in _pname(p) and "enhance" not in _pname(p))
            or _pname(p) in ("text", "description")
            for p in params
        )
        if not has_prompt:
            continue
        kwargs, unfillable = build_kwargs(params, prompt, negative, seed, duration)
        if unfillable:
            continue
        low = name.lower()
        score = sum(k in low for k in ("generate", "video", "infer", "predict", "text"))
        if "image" in low and "text" not in low:
            score -= 2
        if best is None or score > best[0]:
            best = (score, name, kwargs)
    if best is None:
        raise RuntimeError(
            "Could not find a usable text-to-video endpoint in this Space. "
            "Try another Space ID (it must accept a text prompt and return a video)."
        )
    return best[1]


def _make_client(space_id, token):
    from gradio_client import Client

    token = token or None
    try:
        return Client(space_id, token=token, verbose=False)
    except TypeError:  # older gradio_client versions
        return Client(space_id, hf_token=token, verbose=False)


# --------------------------------------------------------------------------
# Backend 1: free Hugging Face Space
# --------------------------------------------------------------------------
def generate_with_space(space_id, token, prompt, negative, seed, duration,
                        on_status=None, timeout=600):
    """Returns (video_bytes, extension)."""
    client = _make_client(space_id, token)
    info = client.view_api(print_info=False, return_format="dict")
    api_name = pick_endpoint(info, prompt, negative, seed, duration)
    params = info["named_endpoints"][api_name]["parameters"]
    kwargs, _ = build_kwargs(params, prompt, negative, seed, duration)

    job = client.submit(api_name=api_name, **kwargs)
    start = time.time()
    while not job.done():
        if time.time() - start > timeout:
            try:
                job.cancel()
            except Exception:
                pass
            raise TimeoutError("The Space took too long to respond (timeout).")
        if on_status:
            try:
                st_ = job.status()
                rank = getattr(st_, "rank", None)
                if rank is not None:
                    on_status(f"In queue - position {rank + 1}")
                else:
                    on_status(f"Generating... {int(time.time() - start)}s")
            except Exception:
                on_status(f"Generating... {int(time.time() - start)}s")
        time.sleep(2)

    result = job.result()
    path = find_video_path(result)
    if not path:
        raise RuntimeError("The Space finished but did not return a video file.")
    with open(path, "rb") as f:
        data = f.read()
    ext = "." + path.rsplit(".", 1)[-1].lower()
    return data, ext


# --------------------------------------------------------------------------
# Backend 2: Hugging Face Inference Providers (credits required)
# --------------------------------------------------------------------------
def generate_with_provider(token, provider, model, prompt, negative, seed):
    """Returns video bytes (mp4)."""
    from huggingface_hub import InferenceClient

    client = InferenceClient(provider=provider, api_key=token)
    kwargs = {"model": model, "seed": int(seed)}
    if negative.strip():
        kwargs["negative_prompt"] = negative.strip()
    try:
        return client.text_to_video(prompt, **kwargs)
    except TypeError:
        return client.text_to_video(prompt, model=model)

# =============================================================
# Geekatplay GameAssetMake — Meshy API client (Image-to-3D, openapi v2)
# (c) Geekatplay Studio / Vladimir Chopine
# =============================================================
import os
import time
import json
import base64
import urllib.request
import urllib.error

MESHY_API_BASE = "https://api.meshy.ai/openapi/v2"
MESHY_USER_AGENT = "ComfyUI-Geekatplay-GameAssetMake"


def _retry_after(headers, default):
    value = headers.get("Retry-After", "")
    return int(value) if value.isdecimal() else default


def encode_image_to_data_uri(image_path):
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    ext = os.path.splitext(image_path)[1].lower().lstrip(".")
    if ext == "jpg":
        ext = "jpeg"
    base64_str = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/{ext};base64,{base64_str}"


def submit_meshy_image_to_3d(api_key, image_path, topology="quad", target_poly_count=30000,
                             enable_pbr=True, output_format="glb"):
    """
    Submits an Image-to-3D task to the Meshy API.
    Returns the task id and the number of seconds before the first poll.
    """
    data_uri = encode_image_to_data_uri(image_path)

    payload = {
        "image_url": data_uri,
        "ai_model": "latest",
        "enable_pbr": enable_pbr,
        "should_texture": True,
        "texture_model": "meshy-7",
        "target_formats": [output_format.lower()],
        "topology": topology,
        "target_polycount": target_poly_count,
        "should_remesh": True,
    }

    req = urllib.request.Request(
        f"{MESHY_API_BASE}/image-to-3d",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": MESHY_USER_AGENT,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            retry_after = _retry_after(resp.headers, 5)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Meshy HTTP {e.code}: {e.read().decode('utf-8', 'replace')}")

    task_id = data.get("id")
    if task_id:
        return task_id, retry_after
    raise RuntimeError("Meshy API response did not include a task id")


def poll_meshy_task(api_key, task_id, timeout_sec=600, poll_interval=5, initial_delay=0):
    """
    Polls Meshy task status until SUCCEEDED, FAILED, or timeout.
    """
    deadline = time.monotonic() + timeout_sec
    delay = initial_delay
    req = urllib.request.Request(
        f"{MESHY_API_BASE}/tasks/{task_id}",
        headers={"Authorization": f"Bearer {api_key}", "User-Agent": MESHY_USER_AGENT},
        method="GET",
    )

    while (remaining := deadline - time.monotonic()) > 0:
        if delay:
            time.sleep(min(delay, remaining))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break

        try:
            with urllib.request.urlopen(req, timeout=min(60, remaining)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                status = data.get("status")

                if status == "SUCCEEDED":
                    return data
                elif status in ("FAILED", "EXPIRED", "CANCELED"):
                    raise RuntimeError(
                        f"Meshy Task {task_id} {status}: "
                        f"{(data.get('task_error') or {}).get('message', 'Unknown')}"
                    )
                delay = _retry_after(resp.headers, poll_interval)
        except urllib.error.HTTPError as e:
            if e.code == 429 or 500 <= e.code < 600:
                delay = _retry_after(e.headers or {}, poll_interval)
            else:
                raise RuntimeError(f"Meshy HTTP {e.code}: {e.read().decode('utf-8', 'replace')}")

    raise TimeoutError(f"Meshy Task {task_id} timed out after {timeout_sec}s")

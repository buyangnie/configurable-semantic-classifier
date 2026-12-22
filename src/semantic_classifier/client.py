"""System One HTTP transport. Credentials are read only for the selected endpoint."""

import http.client
import json
import os
from urllib.parse import urlsplit


class DecisionError(RuntimeError):
    """Failed System One request or invalid model response."""


def decide(settings: dict, payload: dict) -> dict:
    url = urlsplit(settings["base_url"])
    headers = {"Content-Type": "application/json"}
    if env := settings.get("api_key_env"):
        token = os.environ.get(env, "").strip()
        if not token:
            raise DecisionError(f"Set {env} before calling this provider")
        if not token.isascii() or not token.isprintable() or " " in token:
            raise DecisionError(f"Invalid bearer token in {env}")
        headers["Authorization"] = f"Bearer {token}"
    transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = transport(url.hostname, url.port, timeout=settings.get("timeout", 90))
    try:
        path = url.path.rstrip("/") + "/v1/systemone"
        conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise DecisionError(f"System One returned HTTP {response.status} from {url.hostname}")
        return json.loads(response.read())
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DecisionError("System One returned invalid JSON") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise DecisionError(
            f"System One connection to {url.hostname} failed: {type(exc).__name__}"
        ) from exc
    finally:
        conn.close()

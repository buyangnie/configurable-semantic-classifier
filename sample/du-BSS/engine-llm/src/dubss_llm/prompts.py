"""The main prompt comes from the engine's rules and the generic LLM ranker."""

from copy import deepcopy

RETRY_FEEDBACK = (
    'Return only {"labels":["name", "..."]}. Use distinct candidate names exactly as listed. '
    "Put the best match first. Do not add explanations or code fences."
)


SINGLE_LABEL_FEEDBACK = (
    'For this retry return exactly one label, the best match. Only output {"labels":["name"]}. '
    "Copy its name literally. No alternatives or explanations."
)


def retry_request(request: dict, *, top1: bool) -> dict:
    retry = deepcopy(request)
    feedback = SINGLE_LABEL_FEEDBACK if top1 else RETRY_FEEDBACK
    retry["messages"][0]["content"] += "\n" + feedback
    if top1:
        schema = retry.get("response_format", {}).get("json_schema", {}).get("schema")
        if schema is None:
            schema = retry.get("format")
        if isinstance(schema, dict):
            schema["properties"]["labels"]["maxItems"] = 1
    return retry

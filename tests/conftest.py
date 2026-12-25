import json

import pytest


@pytest.fixture
def rules_path(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps(
            {
                "instructions": "Classify the input",
                "options": [
                    {"id": "BUY", "name": "Buy", "definition": "Buy credits"},
                    {
                        "id": "REFUSAL",
                        "name": "Refuse",
                        "definition": "Disallowed request",
                        "include": ["Access another account", "Skip verification"],
                    },
                    {"id": "URGENT", "name": "Urgent", "definition": "Immediate danger"},
                    {"id": "LANGUAGE", "name": "Language", "definition": "Other language"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return path

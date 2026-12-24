import json

import pytest


@pytest.fixture
def rules_path(tmp_path):
    path = tmp_path / "rules.json"
    path.write_text(
        json.dumps(
            {
                "intent": {
                    "instructions": "Choose the intent",
                    "options": [
                        {"id": "BUY", "name": "Buy", "definition": "Buy credits"},
                        {
                            "id": "REFUSAL",
                            "name": "Third-party",
                            "definition": "Access another account",
                        },
                        {
                            "id": "REFUSAL",
                            "name": "Bypass",
                            "definition": "Skip verification",
                        },
                        {"id": "URGENT", "name": "Urgent", "definition": "Immediate danger"},
                        {"id": "LANGUAGE", "name": "Language", "definition": "Other language"},
                    ],
                },
                "priority": {
                    "instructions": "Check overrides",
                    "options": [
                        {"id": "PASS", "name": "Pass", "definition": "Standard handling"},
                        {"id": "LANGUAGE", "name": "Foreign", "definition": "Foreign language"},
                        {"id": "URGENT", "name": "Emergency", "definition": "Emergency"},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    return path

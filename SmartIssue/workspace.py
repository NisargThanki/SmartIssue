"""Workspace settings for SmartIssue.

Each company (or team) that runs SmartIssue has one workspace. It records
which model is active, the priority labels that model predicts (ordered from
most to least urgent), the teams issues can be routed to and the response
targets for each priority. Settings are stored in workspace.json next to
this file, so they survive restarts.
"""

import json
import os

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "workspace.json")
MODELS_DIR = os.path.join(APP_DIR, "models")

DEFAULT_MODEL_FILE = "smartissue_final_bundle.joblib"
CUSTOM_MODEL_FILE = "custom_model_bundle.joblib"

DEFAULT_CONFIG = {
    "workspace_name": "SmartIssue",
    "product_name": "Demo product",
    "model_file": DEFAULT_MODEL_FILE,
    "model_source": "default",
    # Most urgent first. The default model predicts these three labels.
    "labels": ["High", "Medium", "Low"],
    "teams": ["Backend", "Frontend", "Mobile", "QA", "DevOps"],
    # Response target in hours for each label, in the same order as "labels".
    "sla_hours": [24, 72, 336],
    "model_metrics": {
        "dataset": "ISEC SDC 2025 (Mozilla Bugzilla issue reports)",
        "rows": 52748,
        "accuracy": 0.7045,
        "macro_f1": 0.5596,
        "weighted_f1": 0.700,
        "trained_at": None,
    },
}

# Default response targets for label positions beyond the third.
DEFAULT_SLA_BY_RANK = [24, 72, 168, 336, 720]


def load_config():
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config.update(json.load(f))
        except (OSError, json.JSONDecodeError):
            pass
    # Keep SLA list the same length as the label list.
    labels = config["labels"]
    sla = list(config.get("sla_hours", []))
    for i in range(len(sla), len(labels)):
        sla.append(DEFAULT_SLA_BY_RANK[min(i, len(DEFAULT_SLA_BY_RANK) - 1)])
    config["sla_hours"] = sla[: len(labels)]
    return config


def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def model_path(config):
    return os.path.join(MODELS_DIR, config["model_file"])


def reset_to_default_model(config):
    config.update(
        {
            "model_file": DEFAULT_MODEL_FILE,
            "model_source": "default",
            "labels": list(DEFAULT_CONFIG["labels"]),
            "sla_hours": list(DEFAULT_CONFIG["sla_hours"]),
            "model_metrics": dict(DEFAULT_CONFIG["model_metrics"]),
        }
    )
    return config

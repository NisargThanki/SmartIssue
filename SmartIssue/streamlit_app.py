import html as html_lib
import os
from datetime import datetime
from urllib.parse import urlencode

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from database.db import (
    initialize_database,
    save_issue,
    get_all_issues,
    update_issue,
    update_priority,
    delete_issue,
)
from workspace import (
    CUSTOM_MODEL_FILE,
    MODELS_DIR,
    load_config,
    model_path,
    reset_to_default_model,
    save_config,
)
from trainer import check_data, prepare_data, train_model

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

st.set_page_config(
    page_title="SmartIssue · Issue Triage",
    page_icon="🐞",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIG = load_config()

# Priority labels come from the active model, most urgent first.
PRIORITIES = list(CONFIG["labels"])
STATUSES = ["Open", "In Progress", "Resolved"]
TEAMS = ["Unassigned"] + [t for t in CONFIG["teams"] if t and t != "Unassigned"]

RANK_COLORS = ["#EF4444", "#F97316", "#F59E0B", "#10B981", "#06B6D4", "#3B82F6", "#8B5CF6"]
RANK_ACTIONS = [
    "Handle first: escalate to the on-call developer.",
    "Schedule for the current or next sprint.",
    "Add to the backlog and review during grooming.",
]
def rank_palette(n):
    """Colours for n priority levels, most urgent (red) first."""
    if n <= 3:
        return {0: [], 1: ["#EF4444"], 2: ["#EF4444", "#10B981"], 3: ["#EF4444", "#F59E0B", "#10B981"]}[n]
    return [RANK_COLORS[min(i, len(RANK_COLORS) - 1)] for i in range(n)]


PRIORITY_COLORS = dict(zip(PRIORITIES, rank_palette(len(PRIORITIES))))
PRIORITY_RANK = {p: i for i, p in enumerate(PRIORITIES)}
SLA_HOURS = {p: CONFIG["sla_hours"][i] for i, p in enumerate(PRIORITIES)}


def priority_action(label):
    rank = PRIORITY_RANK.get(label, len(PRIORITIES) - 1)
    if rank == 0:
        return RANK_ACTIONS[0]
    if rank == len(PRIORITIES) - 1:
        return RANK_ACTIONS[2]
    return RANK_ACTIONS[1]


STATUS_COLOR = {"Open": "#60A5FA", "In Progress": "#A78BFA", "Resolved": "#10B981"}
TEAM_PALETTE = ["#3B82F6", "#EC4899", "#8B5CF6", "#F59E0B", "#06B6D4", "#10B981", "#F97316", "#EF4444"]
TEAM_COLORS = {"Unassigned": "#94A3B8"}
TEAM_COLORS.update({t: TEAM_PALETTE[i % len(TEAM_PALETTE)] for i, t in enumerate(TEAMS[1:])})
SLA_COLORS = {"On track": "#10B981", "At risk": "#F59E0B", "Breached": "#EF4444", "Met": "#94A3B8"}

EXAMPLES = {
    "Application crash": (
        "Browser crashes when opening the certificate manager",
        "After updating to the latest build, the application crashes every time "
        "the certificate manager is opened. All open tabs are lost and the crash "
        "reporter appears. Reproducible on Windows 11 and Ubuntu 22.04.",
    ),
    "Editor behaviour": (
        "Down arrow inserts multiple line breaks in comment editor",
        "In the comment editor, pressing the down arrow on the last line inserts "
        "two or three empty line breaks instead of keeping the cursor in place.",
    ),
    "Feature request": (
        "Add a dark theme option to the settings page",
        "Provide a dark theme toggle on the settings page so the interface can "
        "match the operating system theme.",
    ),
}

# ------------------------------------------------------------------
# State kept in the page address
# ------------------------------------------------------------------
# Clicking an issue in the list opens a link, which reloads the page.
# Page, theme, filters and the open issue are stored in the address so
# nothing is lost when that happens (and links can be shared with a team).

PAGES = ["Developer dashboard", "Report an issue", "Workspace setup", "Model card"]
PAGE_SLUGS = {"Developer dashboard": "dashboard", "Report an issue": "report", "Workspace setup": "setup", "Model card": "model"}
SLUG_PAGES = {v: k for k, v in PAGE_SLUGS.items()}

QP = st.query_params

if "page" not in st.session_state:
    st.session_state.page = SLUG_PAGES.get(QP.get("page", ""), "Developer dashboard")
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = QP.get("theme", "dark") != "light"
for key, param, default in [
    ("f_query", "q", ""),
    ("f_priority", "priority", "All priorities"),
    ("f_status", "status", "All statuses"),
    ("f_team", "team", "All teams"),
]:
    if key not in st.session_state:
        st.session_state[key] = QP.get(param, default)


def current_params(**overrides):
    params = {
        "page": PAGE_SLUGS[st.session_state.page],
        "theme": "dark" if st.session_state.dark_mode else "light",
    }
    if st.session_state.page == "Developer dashboard":
        for key, param, default in [
            ("f_query", "q", ""),
            ("f_priority", "priority", "All priorities"),
            ("f_status", "status", "All statuses"),
            ("f_team", "team", "All teams"),
        ]:
            value = st.session_state.get(key, default)
            if value and value != default:
                params[param] = value
        if QP.get("issue"):
            params["issue"] = QP.get("issue")
    params.update({k: v for k, v in overrides.items() if v is not None})
    return params


def link_to(**overrides):
    return "?" + urlencode(current_params(**overrides))


# ------------------------------------------------------------------
# Styling
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# Theme (dark / light)
# ------------------------------------------------------------------

THEMES = {
    "dark": {
        "bg": "#0B0D14",
        "glow1": "rgba(139,92,246,.16)",
        "glow2": "rgba(6,182,212,.10)",
        "surface": "#12151F",
        "surface-2": "#161A26",
        "border": "#232838",
        "text": "#E5E7EB",
        "text-strong": "#FFFFFF",
        "muted": "#94A3B8",
        "input-bg": "#0E111A",
        "input-border": "#2A3045",
        "side-bg": "linear-gradient(180deg, #1B1446 0%, #121131 45%, #0D0F1E 100%)",
        "side-border": "#2A2560",
        "side-text": "#C7D2FE",
        "side-strong": "#FFFFFF",
        "side-label": "#A5B4FC",
        "side-card": "rgba(255,255,255,.04)",
        "tint": "100%",
        "shadow": "0 12px 32px rgba(0,0,0,.35)",
        "row-hover": "rgba(255,255,255,.03)",
    },
    "light": {
        "bg": "#F4F6FB",
        "glow1": "rgba(139,92,246,.12)",
        "glow2": "rgba(6,182,212,.10)",
        "surface": "#FFFFFF",
        "surface-2": "#F8FAFC",
        "border": "#E2E8F0",
        "text": "#334155",
        "text-strong": "#0F172A",
        "muted": "#64748B",
        "input-bg": "#FFFFFF",
        "input-border": "#CBD5E1",
        "side-bg": "linear-gradient(180deg, #EEF2FF 0%, #F5F3FF 50%, #FDF2F8 100%)",
        "side-border": "#E0E7FF",
        "side-text": "#475569",
        "side-strong": "#1E1B4B",
        "side-label": "#6366F1",
        "side-card": "rgba(255,255,255,.75)",
        "tint": "72%",
        "shadow": "0 12px 28px rgba(79,70,229,.18)",
        "row-hover": "rgba(99,102,241,.04)",
    },
}

DARK_MODE = st.session_state.get("dark_mode", True)
THEME = THEMES["dark" if DARK_MODE else "light"]

ROOT_VARS = ":root {" + "".join(f"--{k}: {v};" for k, v in THEME.items()) + "}"

BASE_CSS = """
html, body, [class*="css"], .stMarkdown, .stTextInput, .stTextArea, .stSelectbox {
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
}
header[data-testid="stHeader"] {background: transparent; height: 0;}
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer {display: none;}
.stApp {
    background:
        radial-gradient(900px 420px at 100% -10%, var(--glow1), transparent 60%),
        radial-gradient(700px 380px at -10% 110%, var(--glow2), transparent 60%),
        var(--bg);
}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1380px;}

/* Accent text: full colour in dark mode, slightly deeper in light mode for contrast */
.accent {color: color-mix(in srgb, var(--c) var(--tint), black);}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {background: var(--side-bg); border-right: 1px solid var(--side-border);}
section[data-testid="stSidebar"] .block-container {padding-top: 1.5rem;}
.brand {display: flex; align-items: center; gap: .7rem; margin-bottom: 1.3rem;}
.brand-mark {
    width: 40px; height: 40px; border-radius: 11px;
    background: linear-gradient(135deg, #06B6D4, #6366F1 50%, #EC4899);
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 800; font-size: 1rem; box-shadow: 0 6px 18px rgba(99,102,241,.45);
}
.brand-name {font-weight: 800; font-size: 1.15rem; color: var(--side-strong); line-height: 1.1;}
.brand-sub {font-size: .7rem; color: var(--side-label); letter-spacing: .08em; text-transform: uppercase;}

section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .3rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: .5rem .75rem; border-radius: 10px; margin: 0; border: 1px solid transparent;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: rgba(129,140,248,.10);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(99,102,241,.40), rgba(236,72,153,.22));
    border-color: rgba(129,140,248,.40);
}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child:not([data-testid]),
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child:not(:has(p)) {display: none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {font-size: .95rem; font-weight: 600; color: var(--side-strong);}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] .stToggle label p {color: var(--side-strong); font-weight: 600;}

.side-label {
    font-size: .7rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
    color: var(--side-label); margin: 1.3rem 0 .5rem;
}
.side-card {background: var(--side-card); border: 1px solid rgba(129,140,248,.22); border-radius: 12px; padding: .55rem .8rem;}
.side-row {display: flex; justify-content: space-between; align-items: center; font-size: .83rem; padding: .3rem 0; color: var(--side-text);}
.side-row b {color: var(--side-strong); font-weight: 700;}
.side-row b.accent {color: color-mix(in srgb, var(--c) var(--tint), black);}
.side-row .dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: .45rem; background: var(--c);}

/* ---------- Page banner ---------- */
.banner {
    position: relative; overflow: hidden;
    border-radius: 18px; padding: 1.5rem 1.7rem; margin-bottom: 1.6rem;
    background: linear-gradient(120deg, var(--g1) 0%, var(--g2) 55%, var(--g3) 100%);
    box-shadow: var(--shadow);
    display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
}
.banner::after {
    content: ""; position: absolute; right: -60px; top: -80px; width: 260px; height: 260px;
    border-radius: 50%; background: rgba(255,255,255,.10);
}
.crumb {font-size: .78rem; color: rgba(255,255,255,.8); margin-bottom: .3rem; font-weight: 500;}
.page-title {font-size: 1.85rem; font-weight: 800; color: #fff; margin: 0; letter-spacing: -.01em;}
.page-sub {color: rgba(255,255,255,.9); font-size: .95rem; margin-top: .3rem; max-width: 640px;}
.head-meta {display: flex; gap: .5rem; position: relative; z-index: 1; flex-wrap: wrap;}
.banner .pill {color: #fff; background: rgba(255,255,255,.18); border-color: rgba(255,255,255,.4);}
.banner .pill::before {background: #fff;}

/* ---------- Section titles ---------- */
.section {display: flex; align-items: center; gap: .55rem; margin: 1.6rem 0 .8rem;
    font-size: 1.02rem; font-weight: 700; color: var(--text-strong);}
.section::before {content: ""; width: 5px; height: 20px; border-radius: 4px;
    background: linear-gradient(180deg, var(--c, #818CF8), #EC4899);}

/* ---------- Cards ---------- */
.panel {
    background: linear-gradient(160deg, color-mix(in srgb, var(--c, #6366F1) 12%, var(--surface)) 0%, var(--surface) 70%);
    border: 1px solid color-mix(in srgb, var(--c, #6366F1) 30%, var(--border));
    border-top: 4px solid var(--c, #6366F1);
    border-radius: 14px; padding: 1.2rem 1.35rem; height: 100%;
    box-shadow: 0 2px 10px rgba(15,23,42,.04);
}
.panel-title {font-size: .76rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
    color: color-mix(in srgb, var(--c, #818CF8) var(--tint), black); margin-bottom: .9rem;}

.kpi {
    border-radius: 14px; padding: 1rem 1.15rem;
    background: linear-gradient(140deg, color-mix(in srgb, var(--c) 24%, var(--surface)) 0%, var(--surface) 85%);
    border: 1px solid color-mix(in srgb, var(--c) 40%, transparent);
    display: flex; gap: .9rem; align-items: center;
    box-shadow: 0 2px 10px rgba(15,23,42,.04);
}
.kpi-icon {
    flex: 0 0 44px; height: 44px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
    background: var(--c); color: #fff; box-shadow: 0 6px 16px color-mix(in srgb, var(--c) 40%, transparent);
}
.kpi-icon svg {width: 22px; height: 22px;}
.kpi.compact {padding: .8rem .9rem; gap: .7rem;}
.kpi.compact .kpi-icon {flex-basis: 36px; height: 36px; border-radius: 10px;}
.kpi.compact .kpi-icon svg {width: 18px; height: 18px;}
.kpi.compact .kpi-value {font-size: 1.45rem;}
.kpi.compact .kpi-label {white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.kpi-label {font-size: .8rem; color: var(--text); font-weight: 600;}
.kpi-value {font-size: 1.7rem; font-weight: 800; color: var(--text-strong); line-height: 1.15; letter-spacing: -.02em;}
.kpi-foot {font-size: .74rem; font-weight: 600; color: color-mix(in srgb, var(--c) var(--tint), black);}

.pill {
    display: inline-flex; align-items: center; gap: .4rem; white-space: nowrap;
    padding: .2rem .65rem; border-radius: 999px; font-size: .76rem; font-weight: 700;
    color: color-mix(in srgb, var(--c) var(--tint), black);
    background: color-mix(in srgb, var(--c) 16%, transparent);
    border: 1px solid color-mix(in srgb, var(--c) 42%, transparent);
}
.pill::before {content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--c);}
.pill.plain::before {display: none;}

.result-head {display: flex; justify-content: space-between; align-items: center;}
.result-priority {font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; margin: .25rem 0;
    color: color-mix(in srgb, var(--c) var(--tint), black);}
.result-action {color: var(--text); font-size: .92rem; display: flex; gap: .5rem; align-items: center;}
.result-action svg {flex: 0 0 18px; width: 18px; height: 18px; color: var(--c);}
.divider {height: 1px; background: var(--border); margin: 1.1rem 0;}
.sub-label {font-size: .78rem; color: var(--muted); font-weight: 600; margin-bottom: .55rem;}

.bar-row {display: flex; align-items: center; gap: .75rem; margin: .55rem 0;}
.bar-name {width: 84px; font-size: .86rem; color: var(--text-strong); font-weight: 600;}
.bar-track {flex: 1; height: 9px; border-radius: 999px; background: color-mix(in srgb, var(--muted) 18%, transparent); overflow: hidden;}
.bar-fill {height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, color-mix(in srgb, var(--c) 60%, #fff), var(--c));}
.bar-val {width: 42px; text-align: right; font-size: .84rem; font-weight: 700; font-variant-numeric: tabular-nums;
    color: color-mix(in srgb, var(--c) var(--tint), black);}

.term {display: inline-block; margin: 0 .4rem .45rem 0; padding: .22rem .6rem; border-radius: 7px;
    color: color-mix(in srgb, var(--c) var(--tint), black);
    background: color-mix(in srgb, var(--c) 14%, transparent);
    border: 1px solid color-mix(in srgb, var(--c) 40%, transparent);
    font-family: "JetBrains Mono", Consolas, monospace; font-size: .8rem; font-weight: 600;}

.empty {text-align: center; padding: 1.4rem .5rem .6rem; color: var(--muted);}
.empty-icon {width: 54px; height: 54px; margin: 0 auto .8rem; border-radius: 16px; display: flex;
    align-items: center; justify-content: center; color: #fff;
    background: linear-gradient(135deg, #6366F1, #EC4899);}
.empty-icon svg {width: 26px; height: 26px;}
.empty-title {color: var(--text-strong); font-weight: 700; margin-bottom: .3rem; font-size: 1.02rem;}
.how {text-align: left; margin-top: 1.1rem;}
.how-row {display: flex; gap: .7rem; align-items: center; padding: .45rem 0; color: var(--text); font-size: .87rem;}
.how-num {flex: 0 0 26px; height: 26px; border-radius: 8px; display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: .78rem; color: #fff; background: var(--c);}

.detail-title {font-size: 1.15rem; font-weight: 700; color: var(--text-strong); margin: .6rem 0 .5rem;}
.detail-desc {color: var(--text); font-size: .92rem; line-height: 1.65; white-space: pre-wrap;}
.meta {font-size: .78rem; color: var(--muted);}

.step-card {
    border-radius: 14px; padding: 1rem 1.1rem; min-height: 172px;
    background: linear-gradient(160deg, color-mix(in srgb, var(--c) 18%, var(--surface)), var(--surface) 80%);
    border: 1px solid color-mix(in srgb, var(--c) 38%, transparent);
}
.step-num {display: inline-block; font-size: .7rem; font-weight: 800; letter-spacing: .08em; color: #fff;
    background: var(--c); padding: .15rem .5rem; border-radius: 6px;}
.step-title {font-weight: 700; color: var(--text-strong); margin: .55rem 0 .3rem; font-size: .98rem;}
.step-text {color: var(--text); font-size: .84rem; line-height: 1.5;}

.limit-row {display: flex; gap: .65rem; align-items: flex-start; padding: .45rem 0; color: var(--text); font-size: .88rem; line-height: 1.5;}
.limit-row .dot {flex: 0 0 8px; height: 8px; margin-top: .45rem; border-radius: 50%; background: var(--c);}

/* ---------- Tables ---------- */
.tbl-wrap {border: 1px solid var(--border); border-radius: 14px; overflow: auto; max-height: 430px;
    background: var(--surface); box-shadow: 0 2px 10px rgba(15,23,42,.04);}
.tbl {width: 100%; border-collapse: collapse; font-size: .88rem;}
.tbl thead th {
    position: sticky; top: 0; z-index: 1; text-align: left; padding: .7rem .9rem;
    font-size: .72rem; font-weight: 700; letter-spacing: .07em; text-transform: uppercase;
    color: var(--muted); background: var(--surface-2); border-bottom: 1px solid var(--border);
}
.tbl td {padding: .65rem .9rem; border-bottom: 1px solid var(--border); color: var(--text); vertical-align: middle; white-space: nowrap;}
.tbl td.issue-cell {white-space: normal; min-width: 240px; width: 100%;}
.issue-title {font-weight: 600; color: var(--text-strong); line-height: 1.35;}
.issue-meta {font-size: .76rem; color: var(--muted); margin-top: .15rem;}
.sla-tag {font-weight: 700; color: color-mix(in srgb, var(--c) var(--tint), black);}
.tbl tr:last-child td {border-bottom: 0;}
.tbl tbody tr:hover td {background: var(--row-hover);}
.tbl td.key {font-weight: 700; color: color-mix(in srgb, #818CF8 var(--tint), black); white-space: nowrap;}
.tbl td.title {color: var(--text-strong); font-weight: 500;}
.tbl td.date {color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums;}
.tbl tr.best td {background: color-mix(in srgb, #10B981 12%, transparent); font-weight: 700;
    color: color-mix(in srgb, #10B981 var(--tint), black);}
.tbl td.num {font-variant-numeric: tabular-nums;}


/* ---------- Dashboard extras ---------- */
.team {display: inline-flex; align-items: center; gap: .4rem; font-size: .82rem; font-weight: 600; color: var(--text-strong); white-space: nowrap;}
.avatar {width: 22px; height: 22px; border-radius: 7px; display: inline-flex; align-items: center; justify-content: center;
    font-size: .62rem; font-weight: 800; color: #fff; background: var(--c);}
.facts {display: grid; grid-template-columns: 1fr 1fr; gap: .55rem 1rem;}
.facts div {display: flex; flex-direction: column;}
.facts span {font-size: .7rem; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); font-weight: 700;}
.facts b {font-size: .88rem; color: var(--text-strong); font-weight: 600;}
.facts-row {display: flex; justify-content: space-between; align-items: center; padding: .45rem 0;
    border-bottom: 1px dashed var(--border); color: var(--text-strong); font-size: .88rem;}
.facts-row b {font-weight: 600;}
.panel code {font-size: .75rem; padding: .05rem .3rem; border-radius: 4px; background: color-mix(in srgb, var(--muted) 15%, transparent);}

.kcol {background: color-mix(in srgb, var(--c) 7%, var(--surface)); border: 1px solid var(--border);
    border-top: 4px solid var(--c); border-radius: 14px; padding: .9rem; min-height: 360px;}
.kcol-head {display: flex; justify-content: space-between; align-items: center; margin-bottom: .8rem;
    font-weight: 800; color: var(--text-strong); font-size: .92rem;}
.kcount {min-width: 26px; height: 22px; padding: 0 .45rem; border-radius: 999px; display: inline-flex; align-items: center;
    justify-content: center; font-size: .75rem; font-weight: 800; color: #fff; background: var(--c);}
.kcard {background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--c);
    border-radius: 10px; padding: .7rem .8rem; margin-bottom: .6rem; box-shadow: 0 2px 8px rgba(15,23,42,.06);}
.kcard-top {display: flex; justify-content: space-between; align-items: center; margin-bottom: .35rem;}
.kkey {font-size: .75rem; font-weight: 800; color: color-mix(in srgb, #818CF8 var(--tint), black);}
.ktitle {font-size: .88rem; font-weight: 600; color: var(--text-strong); line-height: 1.4; margin-bottom: .55rem;}
.kcard-foot {display: flex; justify-content: space-between; align-items: center; gap: .5rem;}
.kempty {text-align: center; color: var(--muted); font-size: .85rem; padding: 1.5rem 0; border: 1px dashed var(--border); border-radius: 10px;}

/* Tabs */
.stTabs [role="tablist"] {gap: .4rem; border-bottom: 1px solid var(--border);}
.stTabs [role="tab"] {padding: .5rem 1rem; border-radius: 10px 10px 0 0; font-weight: 700;}
.stTabs [role="tab"] p {font-size: .92rem; font-weight: 700; color: var(--muted);}
.stTabs [role="tab"][aria-selected="true"] {background: color-mix(in srgb, #8B5CF6 14%, transparent);}
.stTabs [role="tab"][aria-selected="true"] p {color: color-mix(in srgb, #8B5CF6 var(--tint), black);}
details {border-color: var(--border) !important;}
/* Forms placed inside a bordered container (issue actions) stay flat */
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stForm"] {
    border: 0 !important; background: none !important; padding: 0 !important;
}
details summary p {color: var(--text-strong) !important;}


/* ---------- Developer dashboard ---------- */
.topbar {display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem;
    padding: .2rem 0 1rem; margin-bottom: 1.1rem; border-bottom: 1px solid var(--border);}
.crumb2 {font-size: .78rem; color: var(--muted); font-weight: 600; margin-bottom: .2rem;}
.top-title {font-size: 1.75rem; font-weight: 800; letter-spacing: -.02em;
    background: linear-gradient(90deg, #6366F1, #A855F7 45%, #EC4899); -webkit-background-clip: text; background-clip: text; color: transparent;}
.top-sub {color: var(--text); font-size: .92rem; margin-top: .15rem;}
.topbar .pill {font-size: .74rem;}

.ilist {border: 1px solid var(--border); border-radius: 14px; overflow: auto; max-height: 660px; background: var(--surface);
    box-shadow: 0 2px 10px rgba(15,23,42,.04);}
.igroup-head {position: sticky; top: 0; z-index: 2; display: flex; align-items: center; gap: .5rem;
    padding: .55rem .95rem; font-size: .74rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase;
    color: color-mix(in srgb, var(--c) var(--tint), black);
    background: color-mix(in srgb, var(--c) 10%, var(--surface-2)); border-bottom: 1px solid var(--border);}
.gdot {width: 8px; height: 8px; border-radius: 50%; background: var(--c);}
.gcount {margin-left: auto; min-width: 24px; height: 20px; padding: 0 .4rem; border-radius: 999px; display: inline-flex;
    align-items: center; justify-content: center; color: #fff; background: var(--c); font-size: .72rem; letter-spacing: 0;}
a.irow {display: grid; grid-template-columns: minmax(0, 1fr) 96px 118px 128px; gap: .6rem; align-items: center;
    padding: .7rem .95rem .7rem 1rem; border-bottom: 1px solid var(--border); border-left: 4px solid transparent;
    text-decoration: none !important; color: inherit !important; transition: background .12s;}
a.irow:hover {background: color-mix(in srgb, var(--c) 8%, transparent); border-left-color: color-mix(in srgb, var(--c) 55%, transparent);}
a.irow.sel {background: color-mix(in srgb, #8B5CF6 14%, transparent); border-left-color: #8B5CF6;}
.irow-main {display: flex; flex-direction: column; min-width: 0;}
.irow-title {font-weight: 600; color: var(--text-strong); line-height: 1.35; font-size: .9rem;}
.irow-meta {font-size: .75rem; color: var(--muted); margin-top: .15rem;}
.irow-cell {white-space: nowrap;}
a.irow .team {font-size: .8rem;}

.hint {display: flex; gap: .5rem; align-items: center; margin-top: .8rem; padding: .55rem .7rem; border-radius: 10px;
    font-size: .84rem; color: var(--text-strong);
    background: color-mix(in srgb, var(--c) 10%, transparent); border: 1px solid color-mix(in srgb, var(--c) 30%, transparent);}
.hint svg {flex: 0 0 16px; width: 16px; height: 16px; color: var(--c);}
a.open-link {font-weight: 700; font-size: .88rem; text-decoration: none !important;
    color: color-mix(in srgb, #8B5CF6 var(--tint), black) !important;}
a.open-link:hover {text-decoration: underline !important;}
a.kcard {display: block; text-decoration: none !important; color: inherit !important; transition: transform .12s, box-shadow .12s;}
a.kcard:hover {transform: translateY(-2px); box-shadow: 0 8px 18px rgba(15,23,42,.14);}

/* ---------- Widgets ---------- */
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 700; font-size: .88rem;}
.stFormSubmitButton > button, .stButton > button[kind="primary"] {
    border-radius: 10px; font-weight: 700; border: 0 !important;
    background: linear-gradient(90deg, #6366F1, #8B5CF6 50%, #EC4899) !important; color: #fff !important;
    box-shadow: 0 8px 20px rgba(139,92,246,.30);
}
.stFormSubmitButton > button:hover {filter: brightness(1.08);}
.stButton > button:disabled {opacity: .4; box-shadow: none; filter: grayscale(.4);}
.stDownloadButton > button {border: 1px solid #06B6D4 !important; color: color-mix(in srgb, #06B6D4 var(--tint), black) !important;
    background: rgba(6,182,212,.10) !important;}
div[data-testid="stForm"] {
    border: 1px solid rgba(129,140,248,.35); border-top: 4px solid #818CF8; border-radius: 14px;
    background: linear-gradient(160deg, color-mix(in srgb, #6366F1 10%, var(--surface)), var(--surface) 70%);
    padding: 1.25rem 1.35rem;
}
label[data-testid="stWidgetLabel"] p {font-weight: 600; color: var(--text-strong);}
"""

# Streamlit's own widgets follow the dark base theme in config.toml.
# In light mode these rules repaint them to match.
LIGHT_WIDGET_CSS = """
.stApp, [data-testid="stAppViewContainer"] {color: var(--text);}
.stMarkdown p, .stMarkdown li {color: var(--text);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: var(--muted) !important;}

/* Text boxes and dropdowns (selectors cover old and new Streamlit versions) */
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
.stSelectbox [role="group"], .stMultiSelect > div > [role="group"], .stMultiSelect [data-rac] > [role="group"],
[data-testid="stFileUploaderDropzone"], [data-testid="stNumberInputContainer"], div[data-baseweb="input"], div[data-baseweb="base-input"],
div[data-baseweb="textarea"], div[data-baseweb="select"] > div {
    background: var(--input-bg) !important; border-color: var(--input-border) !important;
}
.stApp input[type="text"], .stApp textarea, .stApp [role="combobox"] {
    background: var(--input-bg) !important; color: var(--text-strong) !important;
    -webkit-text-fill-color: var(--text-strong) !important; caret-color: var(--text-strong);
}
.stApp input::placeholder, .stApp textarea::placeholder {color: #94A3B8 !important; -webkit-text-fill-color: #94A3B8 !important;}
[data-testid="stFileUploaderDropzone"] button {background: var(--surface-2) !important; border: 1px solid var(--input-border) !important;}
[data-testid="stFileChip"] {background: var(--surface-2) !important; border: 1px solid var(--border) !important;}
[data-testid="stFileUploaderDropzone"] *, [data-testid="stFileChip"] * {color: var(--text-strong) !important;}
.stMultiSelect input, [data-testid="stNumberInputContainer"] input {background: transparent !important;}
.stSelectbox svg, div[data-baseweb="select"] svg {color: var(--muted) !important; fill: var(--muted) !important;}
div[data-baseweb="select"] div, div[data-baseweb="select"] span {color: var(--text-strong) !important;}

/* Dropdown menus */
[role="listbox"], div[data-baseweb="popover"] ul, div[data-baseweb="menu"] {
    background: #FFFFFF !important; border: 1px solid var(--border) !important;
    box-shadow: 0 12px 28px rgba(15,23,42,.12) !important;
}
[role="option"], div[data-baseweb="popover"] li {color: var(--text-strong) !important; background: transparent !important;}
[role="option"] * {color: var(--text-strong) !important;}
[role="option"]:hover, [role="option"][data-focused="true"], [role="option"][aria-selected="true"],
div[data-baseweb="popover"] li:hover {background: #EEF2FF !important;}

/* Checkbox and toggle */
.stCheckbox p, .stToggle p {color: var(--text-strong) !important;}
label:has(input[role="switch"]:not(:checked)) > div:first-of-type {background-color: #CBD5E1 !important;}
label:has(> span > input[type="checkbox"]:not([role="switch"]):not(:checked)) > div:first-of-type {
    background: #FFFFFF !important; border-color: #94A3B8 !important;
}

/* Buttons, containers, misc */
.stButton > button:not([kind="primary"]) {
    background: var(--surface) !important; color: var(--text-strong) !important; border: 1px solid var(--input-border) !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {border-color: var(--border) !important; background: var(--surface);}
hr {border-color: var(--border) !important; background: var(--border) !important;}
[data-testid="stToast"] {background: #FFFFFF !important; border: 1px solid var(--border);}
[data-testid="stToast"] * {color: var(--text-strong) !important;}
[data-testid="stSidebarCollapseButton"] svg, [data-testid="stSidebarCollapsedControl"] svg {color: var(--muted) !important;}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {background: var(--surface) !important; color: var(--text-strong) !important;}
"""

st.markdown(
    "<style>" + ROOT_VARS + BASE_CSS + ("" if DARK_MODE else LIGHT_WIDGET_CSS) + "</style>",
    unsafe_allow_html=True,
)


def html(markup):
    """Render HTML. Lines are stripped so Markdown doesn't treat
    indented HTML as a code block."""
    lines = [line.strip() for line in markup.splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def esc(text):
    return html_lib.escape(str(text))


ICONS = {
    "stack": '<path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11Z"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    "layers": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/>',
    "spark": '<path d="M9.94 14.06 4 20"/><path d="m14 4 1.5 3.5L19 9l-3.5 1.5L14 14l-1.5-3.5L9 9l3.5-1.5Z"/>',
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
}


def icon(name):
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )


def pill(label, color="#A5B4FC", plain=False):
    cls = "pill plain" if plain else "pill"
    return f'<span class="{cls}" style="--c:{color}">{esc(label)}</span>'


def issue_key(issue_id):
    return f"SI-{int(issue_id):04d}"


BANNERS = {
    "new": ("#4F46E5", "#7C3AED", "#DB2777"),
    "dash": ("#0E7490", "#2563EB", "#7C3AED"),
    "model": ("#7C3AED", "#C026D3", "#F97316"),
    "setup": ("#0891B2", "#059669", "#65A30D"),
}


def page_header(theme, crumb, title, subtitle, meta=""):
    g1, g2, g3 = BANNERS[theme]
    html(
        f"""
        <div class="banner" style="--g1:{g1};--g2:{g2};--g3:{g3}">
            <div style="position:relative;z-index:1">
                <div class="crumb">SmartIssue &rsaquo; {crumb}</div>
                <div class="page-title">{title}</div>
                <div class="page-sub">{subtitle}</div>
            </div>
            <div class="head-meta">{meta}</div>
        </div>
        """
    )


def section(title, color="#818CF8"):
    html(f'<div class="section" style="--c:{color}">{title}</div>')


def kpi(label, value, foot, color, icon_name, compact=False):
    html(
        f"""
        <div class="kpi{' compact' if compact else ''}" style="--c:{color}">
            <div class="kpi-icon">{icon(icon_name)}</div>
            <div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-foot">{foot}</div>
            </div>
        </div>
        """
    )


def bars(values, fmt, colors, scale=None):
    top = scale or max(values.values()) or 1
    out = ""
    for name, value in values.items():
        out += (
            f'<div class="bar-row" style="--c:{colors[name]}">'
            f'<span class="bar-name">{name}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{value / top * 100:.0f}%"></div></div>'
            f'<span class="bar-val">{fmt(value)}</span></div>'
        )
    return out


def team_chip(team):
    color = TEAM_COLORS.get(team, "#94A3B8")
    initials = "–" if team == "Unassigned" else team[:2].upper()
    return (
        f'<span class="team" style="--c:{color}"><span class="avatar">{initials}</span>{esc(team)}</span>'
    )


TERM_COLORS = ["#22D3EE", "#A78BFA", "#F472B6", "#FBBF24", "#34D399", "#60A5FA"]


# ------------------------------------------------------------------
# Data and model
# ------------------------------------------------------------------

initialize_database()


@st.cache_resource
def load_model(path, modified_time):
    # modified_time is part of the cache key, so a newly trained model is picked up.
    return joblib.load(path)


ACTIVE_MODEL_PATH = model_path(CONFIG)
if not os.path.exists(ACTIVE_MODEL_PATH):
    CONFIG = reset_to_default_model(CONFIG)
    ACTIVE_MODEL_PATH = model_path(CONFIG)

bundle = load_model(ACTIVE_MODEL_PATH, os.path.getmtime(ACTIVE_MODEL_PATH))
model = bundle["model"]
vectorizer = bundle["vectorizer"]
CLASSES = list(model.classes_)
FEATURE_NAMES = vectorizer.get_feature_names_out()


def predict_issue(text):
    """Predict the priority, a relative score per label and the terms that
    contributed most to the prediction."""
    features = vectorizer.transform([text])
    prediction = model.predict(features)[0]

    # LinearSVC gives decision scores, not probabilities. A softmax turns
    # them into relative scores for display.
    scores = np.atleast_1d(model.decision_function(features)[0])
    if len(CLASSES) == 2:
        scores = np.array([-scores[0], scores[0]])
    exp_scores = np.exp(scores - scores.max())
    relative = dict(zip(CLASSES, exp_scores / exp_scores.sum()))

    # Contribution of each term = TF-IDF weight x class coefficient.
    class_index = CLASSES.index(prediction)
    if len(CLASSES) == 2:
        coef = model.coef_[0] * (1 if class_index == 1 else -1)
    else:
        coef = model.coef_[class_index]
    row = features.tocoo()
    contributions = row.data * coef[row.col]
    order = np.argsort(contributions)[::-1]
    terms = [FEATURE_NAMES[row.col[i]] for i in order[:6] if contributions[i] > 0]

    return prediction, relative, terms


def format_age(hours):
    if hours < 1:
        return f"{max(int(hours * 60), 1)}m"
    if hours < 48:
        return f"{int(hours)}h"
    return f"{int(hours // 24)}d"


def sla_state(row):
    if row["status"] == "Resolved":
        return "Met"
    target = SLA_HOURS.get(row["priority"], max(SLA_HOURS.values()))
    used = row["age_hours"] / target
    if used >= 1:
        return "Breached"
    if used >= 0.75:
        return "At risk"
    return "On track"


def load_issues():
    rows = get_all_issues()
    df = pd.DataFrame(
        rows,
        columns=["id", "title", "description", "priority", "status", "created_at", "assignee", "updated_at"],
    )
    if df.empty:
        return df
    df["key"] = df["id"].apply(issue_key)
    # SQLite CURRENT_TIMESTAMP is UTC; show times in the computer's local time.
    local_tz = datetime.now().astimezone().tzinfo
    for col in ("created_at", "updated_at"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_convert(local_tz).dt.tz_localize(None)
    now = pd.Timestamp(datetime.now())
    df["age_hours"] = (now - df["created_at"]).dt.total_seconds().clip(lower=0) / 3600
    df["age"] = df["age_hours"].apply(format_age)
    df["sla"] = df.apply(sla_state, axis=1)
    df["assignee"] = df["assignee"].where(df["assignee"].isin(TEAMS), "Unassigned")
    df["rank"] = df["priority"].map(PRIORITY_RANK).fillna(len(PRIORITIES))
    df["done"] = (df["status"] == "Resolved").astype(int)
    # Open work first, then by priority, then newest first.
    return df.sort_values(["done", "rank", "created_at"], ascending=[True, True, False]).reset_index(drop=True)


def p_color(label):
    return PRIORITY_COLORS.get(label, "#94A3B8")


# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

issues_df = load_issues()

with st.sidebar:
    html(
        f"""
        <div class="brand">
            <div class="brand-mark">SI</div>
            <div>
                <div class="brand-name">{esc(CONFIG['workspace_name'])}</div>
                <div class="brand-sub">AI issue triage</div>
            </div>
        </div>
        """
    )
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")

    html('<div class="side-label">Appearance</div>')
    st.toggle("Dark mode", key="dark_mode")

    open_count = 0 if issues_df.empty else int((issues_df["status"] != "Resolved").sum())
    top_open = 0 if issues_df.empty else int(
        ((issues_df["status"] != "Resolved") & (issues_df["priority"] == PRIORITIES[0])).sum()
    )
    metrics = CONFIG.get("model_metrics", {})
    source = "Default model" if CONFIG["model_source"] == "default" else "Custom model"
    html(
        f"""
        <div class="side-label">Workspace</div>
        <div class="side-card">
            <div class="side-row"><span>Product</span><b>{esc(CONFIG['product_name'])}</b></div>
            <div class="side-row"><span><span class="dot" style="--c:#A78BFA"></span>Open issues</span><b>{open_count}</b></div>
            <div class="side-row"><span><span class="dot" style="--c:{p_color(PRIORITIES[0])}"></span>{esc(PRIORITIES[0])} open</span><b>{top_open}</b></div>
        </div>
        <div class="side-label">Active model</div>
        <div class="side-card">
            <div class="side-row"><span>Source</span><b>{source}</b></div>
            <div class="side-row"><span>Labels</span><b>{len(PRIORITIES)}</b></div>
            <div class="side-row"><span>Accuracy</span><b class="accent" style="--c:#10B981">{metrics.get('accuracy', 0) * 100:.1f}%</b></div>
            <div class="side-row"><span>Weighted F1</span><b class="accent" style="--c:#F59E0B">{metrics.get('weighted_f1', 0):.3f}</b></div>
        </div>
        <div class="side-label">Project</div>
        <div class="side-row">INFO-6148 NLP 1 · Fanshawe College</div>
        """
    )


# ------------------------------------------------------------------
# Developer dashboard (home)
# ------------------------------------------------------------------

if page == "Developer dashboard":

    html(
        f"""
        <div class="topbar">
            <div>
                <div class="crumb2">{esc(CONFIG['workspace_name'])} › {esc(CONFIG['product_name'])}</div>
                <div class="top-title">Issue queue</div>
                <div class="top-sub">Open issues ranked by AI-predicted priority. Click an issue to see the full problem.</div>
            </div>
            <div class="head-meta">{pill("Live", "#10B981")}{pill(source, "#8B5CF6", plain=True)}</div>
        </div>
        """
    )

    df = issues_df

    if df.empty:
        html(
            f"""
            <div class="panel" style="--c:#06B6D4"><div class="empty">
                <div class="empty-icon">{icon("inbox")}</div>
                <div class="empty-title">No issues yet</div>
                Issues reported on the <b>Report an issue</b> page appear here, ranked by priority.
            </div></div>
            """
        )
    else:
        open_df = df[df["status"] != "Resolved"]
        k_cols = st.columns(len(PRIORITIES) + 3)
        with k_cols[0]:
            kpi("Open", len(open_df), f"{len(df)} in total", "#3B82F6", "inbox", compact=True)
        for i, label in enumerate(PRIORITIES, start=1):
            with k_cols[i]:
                count = int((open_df["priority"] == label).sum())
                kpi(label, count, "open", p_color(label), "alert" if i == 1 else "layers", compact=True)
        with k_cols[len(PRIORITIES) + 1]:
            breached = int((open_df["sla"] == "Breached").sum())
            kpi("Breached SLA", breached, f"{int((open_df['sla'] == 'At risk').sum())} at risk", "#F97316", "target", compact=True)
        with k_cols[len(PRIORITIES) + 2]:
            kpi("Unassigned", int((open_df["assignee"] == "Unassigned").sum()), "need a team", "#8B5CF6", "stack", compact=True)

        # ---------------- Filters ----------------
        html('<div style="height:.9rem"></div>')
        t1, t2, t3, t4, t5 = st.columns([2.4, 1.1, 1.1, 1.1, 0.9])
        t1.text_input("Search", key="f_query", placeholder="Search by key, title or description")
        for widget_key, options in [
            ("f_priority", ["All priorities"] + PRIORITIES),
            ("f_status", ["All statuses"] + STATUSES),
            ("f_team", ["All teams"] + TEAMS),
        ]:
            if st.session_state[widget_key] not in options:
                st.session_state[widget_key] = options[0]
        t2.selectbox("Priority", ["All priorities"] + PRIORITIES, key="f_priority")
        t3.selectbox("Status", ["All statuses"] + STATUSES, key="f_status")
        t4.selectbox("Team", ["All teams"] + TEAMS, key="f_team")

        view = df
        if st.session_state.f_priority != "All priorities":
            view = view[view["priority"] == st.session_state.f_priority]
        if st.session_state.f_status != "All statuses":
            view = view[view["status"] == st.session_state.f_status]
        if st.session_state.f_team != "All teams":
            view = view[view["assignee"] == st.session_state.f_team]
        q = st.session_state.f_query.strip()
        if q:
            view = view[
                view["key"].str.contains(q, case=False, regex=False)
                | view["title"].str.contains(q, case=False, regex=False)
                | view["description"].str.contains(q, case=False, regex=False)
            ]

        export = view[["key", "title", "description", "priority", "status", "assignee", "sla", "created_at", "updated_at"]]
        t5.write("")
        t5.download_button(
            "Export CSV",
            export.to_csv(index=False).encode("utf-8"),
            file_name="smartissue_issues.csv",
            mime="text/csv",
            use_container_width=True,
        )

        # Which issue is open in the detail panel
        selected_id = None
        try:
            selected_id = int(QP.get("issue", ""))
        except ValueError:
            pass
        if view.empty:
            selected_id = None
        elif selected_id not in set(view["id"]):
            selected_id = int(view.iloc[0]["id"])

        queue_tab, board_tab, insight_tab = st.tabs(["Queue", "Board", "Insights"])

        # ---------------- Queue ----------------
        with queue_tab:
            left, right = st.columns([1.9, 1], gap="medium")

            with left:
                if view.empty:
                    html(
                        '<div class="panel" style="--c:#94A3B8"><div class="empty">'
                        '<div class="empty-title">No issues match these filters</div>'
                        "Clear a filter or change the search.</div></div>"
                    )
                else:
                    groups = ""
                    open_view = view[view["status"] != "Resolved"]
                    done_view = view[view["status"] == "Resolved"]
                    sections = [(label, open_view[open_view["priority"] == label]) for label in PRIORITIES]
                    other = open_view[~open_view["priority"].isin(PRIORITIES)]
                    if len(other):
                        sections.append(("Other labels", other))
                    sections.append(("Resolved", done_view))

                    for label, items in sections:
                        if items.empty:
                            continue
                        color = SLA_COLORS["Met"] if label == "Resolved" else p_color(label)
                        rows = "".join(
                            f"""
                            <a class="irow{' sel' if int(r.id) == selected_id else ''}" href="{link_to(issue=int(r.id))}" target="_self"
                               style="--c:{p_color(r.priority)}">
                                <span class="irow-main">
                                    <span class="irow-title">{esc(r.title)}</span>
                                    <span class="irow-meta"><span class="kkey">{r.key}</span> · opened {r.age} ago ·
                                    <span class="sla-tag" style="--c:{SLA_COLORS[r.sla]}">SLA {r.sla.lower()}</span></span>
                                </span>
                                <span class="irow-cell">{pill(r.priority, p_color(r.priority))}</span>
                                <span class="irow-cell">{pill(r.status, STATUS_COLOR.get(r.status, "#94A3B8"))}</span>
                                <span class="irow-cell team-cell">{team_chip(r.assignee)}</span>
                            </a>
                            """
                            for r in items.itertuples()
                        )
                        groups += (
                            f'<div class="igroup-head" style="--c:{color}"><span class="gdot"></span>{esc(label)}'
                            f'<span class="gcount">{len(items)}</span></div>{rows}'
                        )
                    html(f'<div class="ilist">{groups}</div>')
                st.caption(f"{len(view)} of {len(df)} issues · open issues first, ranked by priority, newest first")

            with right:
                with st.container(border=True):
                    html('<div class="panel-title" style="--c:#EC4899;margin-bottom:.3rem">Issue details</div>')
                    if selected_id is None:
                        st.caption("Select an issue in the list to see it here.")
                    else:
                        issue = df[df["id"] == selected_id].iloc[0]
                        target = SLA_HOURS.get(issue["priority"], max(SLA_HOURS.values()))
                        html(
                            f"""
                            <div>
                                {pill(issue['key'], "#6366F1", plain=True)}
                                {pill(issue['priority'] + ' priority', p_color(issue['priority']))}
                                {pill(issue['status'], STATUS_COLOR.get(issue['status'], '#94A3B8'))}
                            </div>
                            <div class="detail-title">{esc(issue['title'])}</div>
                            <div class="detail-desc">{esc(issue['description'])}</div>
                            <div class="hint" style="--c:{p_color(issue['priority'])}">{icon("arrow")}<span>{priority_action(issue['priority'])}</span></div>
                            <div class="divider"></div>
                            <div class="facts">
                                <div><span>Team</span><b>{issue['assignee']}</b></div>
                                <div><span>SLA</span><b class="accent" style="--c:{SLA_COLORS[issue['sla']]}">{issue['sla']}</b></div>
                                <div><span>Age</span><b>{issue['age']}</b></div>
                                <div><span>Target</span><b>{format_age(target)}</b></div>
                                <div><span>Created</span><b>{issue['created_at']:%b %d, %H:%M}</b></div>
                                <div><span>Updated</span><b>{issue['updated_at']:%b %d, %H:%M}</b></div>
                            </div>
                            <div class="divider"></div>
                            """
                        )
                        with st.form(f"update_{selected_id}", border=False):
                            a1, a2 = st.columns(2)
                            current_status = issue["status"] if issue["status"] in STATUSES else "Open"
                            new_status = a1.selectbox("Status", STATUSES, index=STATUSES.index(current_status))
                            new_team = a2.selectbox("Team", TEAMS, index=TEAMS.index(issue["assignee"]))
                            if st.form_submit_button("Save changes", use_container_width=True):
                                if new_status == current_status and new_team == issue["assignee"]:
                                    st.toast("No changes to save")
                                else:
                                    update_issue(selected_id, new_status, new_team)
                                    st.toast(f"{issue['key']} updated")
                                    st.rerun()

                        with st.expander("Delete issue"):
                            confirm = st.checkbox("I understand this cannot be undone", key=f"confirm_{selected_id}")
                            if st.button("Delete permanently", use_container_width=True, disabled=not confirm):
                                delete_issue(selected_id)
                                if "issue" in st.query_params:
                                    del st.query_params["issue"]
                                st.toast(f"{issue['key']} deleted")
                                st.rerun()

        # ---------------- Board ----------------
        with board_tab:
            cols = st.columns(3, gap="medium")
            for col, status in zip(cols, STATUSES):
                items = view[view["status"] == status]
                cards = "".join(
                    f"""
                    <a class="kcard" href="{link_to(issue=int(r.id))}" target="_self" style="--c:{p_color(r.priority)}">
                        <div class="kcard-top"><span class="kkey">{r.key}</span>{pill(r.priority, p_color(r.priority))}</div>
                        <div class="ktitle">{esc(r.title)}</div>
                        <div class="kcard-foot">{team_chip(r.assignee)}<span class="meta">{r.age} · SLA {r.sla.lower()}</span></div>
                    </a>
                    """
                    for r in items.itertuples()
                ) or '<div class="kempty">No issues</div>'
                with col:
                    html(
                        f"""
                        <div class="kcol" style="--c:{STATUS_COLOR[status]}">
                            <div class="kcol-head"><span>{status}</span><span class="kcount">{len(items)}</span></div>
                            {cards}
                        </div>
                        """
                    )
            st.caption("Click a card to open it in the Queue view.")

        # ---------------- Insights ----------------
        with insight_tab:
            open_view = view[view["status"] != "Resolved"]
            i1, i2, i3 = st.columns(3, gap="medium")
            with i1:
                counts = view["priority"].value_counts().reindex(PRIORITIES, fill_value=0)
                html(
                    f"""<div class="panel" style="--c:#F97316"><div class="panel-title">By priority</div>
                    {bars({p: int(counts[p]) for p in PRIORITIES}, str, PRIORITY_COLORS)}</div>"""
                )
            with i2:
                s_counts = view["status"].value_counts().reindex(STATUSES, fill_value=0)
                html(
                    f"""<div class="panel" style="--c:#06B6D4"><div class="panel-title">By status</div>
                    {bars({s: int(s_counts[s]) for s in STATUSES}, str, STATUS_COLOR)}</div>"""
                )
            with i3:
                sla_order = ["On track", "At risk", "Breached"]
                sla_counts = open_view["sla"].value_counts().reindex(sla_order, fill_value=0)
                html(
                    f"""<div class="panel" style="--c:#EF4444"><div class="panel-title">SLA (open issues)</div>
                    {bars({k: int(sla_counts[k]) for k in sla_order}, str, SLA_COLORS)}</div>"""
                )
            html('<div style="height:1rem"></div>')
            w1, w2 = st.columns([1.2, 1], gap="medium")
            with w1:
                load = open_view["assignee"].value_counts().reindex(TEAMS, fill_value=0)
                html(
                    f"""<div class="panel" style="--c:#8B5CF6"><div class="panel-title">Open workload by team</div>
                    {bars({t: int(load[t]) for t in TEAMS}, str, TEAM_COLORS)}</div>"""
                )
            with w2:
                sla_rows = "".join(
                    f'<div class="facts-row"><span>{pill(p, p_color(p))}</span>'
                    f'<b>Respond within {format_age(SLA_HOURS[p])}</b></div>'
                    for p in PRIORITIES
                )
                html(
                    f"""<div class="panel" style="--c:#10B981"><div class="panel-title">Response targets</div>
                    {sla_rows}
                    <div class="meta" style="margin-top:.8rem">Change these on the Workspace setup page.</div></div>"""
                )


# ------------------------------------------------------------------
# Report an issue (user side)
# ------------------------------------------------------------------

elif page == "Report an issue":

    page_header(
        "new",
        "Report an issue",
        "Report an issue",
        f"Describe the problem with {esc(CONFIG['product_name'])} in plain English. The model predicts its "
        "priority and adds it to the developer dashboard.",
        pill("Model online", "#fff") + pill(f"{len(PRIORITIES)} priority levels", "#fff", plain=True),
    )

    for key in ("issue_title", "issue_description"):
        st.session_state.setdefault(key, "")

    def load_example():
        choice = st.session_state.example_choice
        if choice in EXAMPLES:
            st.session_state.issue_title, st.session_state.issue_description = EXAMPLES[choice]

    left, right = st.columns([1.35, 1], gap="large")

    with left:
        st.selectbox(
            "Start from an example (optional)",
            ["Select an example…"] + list(EXAMPLES),
            key="example_choice",
            on_change=load_example,
        )
        with st.form("issue_form", clear_on_submit=False):
            title = st.text_input(
                "Title", key="issue_title", placeholder="Short summary, e.g. Upload fails for files over 2 GB"
            )
            description = st.text_area(
                "Description",
                key="issue_description",
                height=190,
                placeholder="What happened, what you expected, and the steps to reproduce it.",
            )
            submitted = st.form_submit_button("Analyze and submit  →", use_container_width=True)

    with right:
        if submitted:
            if title.strip() and description.strip():
                prediction, relative, terms = predict_issue(title + " " + description)
                new_id = save_issue(title.strip(), description.strip(), prediction)
                st.session_state.last_result = (prediction, relative, terms, new_id)
                st.toast(f"{issue_key(new_id)} added to the developer dashboard")
            else:
                st.warning("Enter both a title and a description.")

        result = st.session_state.get("last_result")
        if result:
            prediction, relative, terms, new_id = result
            term_html = "".join(
                f'<span class="term" style="--c:{TERM_COLORS[i % len(TERM_COLORS)]}">{esc(t)}</span>'
                for i, t in enumerate(terms)
            ) or '<span class="meta">No strong indicator terms found.</span>'
            score_labels = [p for p in PRIORITIES if p in relative] + [c for c in relative if c not in PRIORITIES]
            html(
                f"""
                <div class="panel" style="--c:{p_color(prediction)}">
                    <div class="result-head">
                        <div class="panel-title" style="margin:0">Triage result</div>
                        {pill(issue_key(new_id), "#6366F1", plain=True)}
                    </div>
                    <div class="result-priority">{esc(prediction)} priority</div>
                    <div class="result-action">{icon("arrow")}<span>{priority_action(prediction)}</span></div>
                    <div class="divider"></div>
                    <div class="sub-label">Relative score by class</div>
                    {bars({p: relative[p] for p in score_labels}, lambda v: f"{v * 100:.0f}%", {p: p_color(p) for p in score_labels}, scale=1)}
                    <div class="divider"></div>
                    <div class="sub-label">Top indicator terms</div>
                    {term_html}
                    <div class="divider"></div>
                    <a class="open-link" href="{link_to(page='dashboard', issue=new_id)}" target="_self">Open {issue_key(new_id)} in the developer dashboard →</a>
                </div>
                """
            )
            st.caption(
                "Scores come from the SVM decision function and are relative, not calibrated "
                "probabilities. Treat the result as a triage suggestion."
            )
        else:
            html(
                f"""
                <div class="panel" style="--c:#8B5CF6">
                    <div class="panel-title">Triage result</div>
                    <div class="empty">
                        <div class="empty-icon">{icon("spark")}</div>
                        <div class="empty-title">No analysis yet</div>
                        <div>Submit an issue to see its predicted priority.</div>
                    </div>
                    <div class="how">
                        <div class="how-row"><span class="how-num" style="--c:#06B6D4">1</span>Text is converted to TF-IDF features</div>
                        <div class="how-row"><span class="how-num" style="--c:#6366F1">2</span>A Linear SVM scores each priority level</div>
                        <div class="how-row"><span class="how-num" style="--c:#EC4899">3</span>The issue is saved for developers to review</div>
                    </div>
                </div>
                """
            )


# ------------------------------------------------------------------
# Workspace setup: bring your own labelled data
# ------------------------------------------------------------------

elif page == "Workspace setup":

    page_header(
        "setup",
        "Workspace setup",
        "Set up SmartIssue for your team",
        "Train the priority model on your own labelled issues, choose your priority levels "
        "and teams. A web, cloud or mobile team each get a model that fits their product.",
        pill("Bring your own data", "#fff", plain=True),
    )

    train_tab, settings_tab, model_tab = st.tabs(
        ["1 · Train on your data", "2 · Teams and targets", "3 · Active model"]
    )

    # ---------------- Train ----------------
    with train_tab:
        html(
            f"""
            <div class="panel" style="--c:#06B6D4">
                <div class="panel-title">What you need</div>
                <div class="how-row"><span class="how-num" style="--c:#06B6D4">1</span>
                    A CSV export of past issues from your tracker (Jira, GitHub, Azure DevOps, Bugzilla…)</div>
                <div class="how-row"><span class="how-num" style="--c:#6366F1">2</span>
                    One or more text columns, such as title and description</div>
                <div class="how-row"><span class="how-num" style="--c:#EC4899">3</span>
                    A priority column your team already filled in (for example P1/P2/P3 or Critical/Major/Minor)</div>
                <div class="meta" style="margin-top:.6rem">At least 30 rows and 5 examples per priority level.
                More labelled history gives a more reliable model.</div>
            </div>
            """
        )
        template = pd.DataFrame(
            {
                "title": ["Checkout page returns 500 error", "Typo on the pricing page", "Add CSV export to reports"],
                "description": [
                    "Customers cannot pay; the checkout API returns HTTP 500 since the last deploy.",
                    "The word 'monthly' is misspelled in the pricing table.",
                    "Users would like to export report tables to CSV.",
                ],
                "priority": ["High", "Low", "Medium"],
            }
        )
        html('<div style="height:.6rem"></div>')
        st.download_button(
            "Download CSV template",
            template.to_csv(index=False).encode("utf-8"),
            file_name="smartissue_training_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload labelled issues (CSV)", type=["csv"])
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded)
            except UnicodeDecodeError:
                uploaded.seek(0)
                raw = pd.read_csv(uploaded, encoding="latin-1")
            except Exception as error:  # noqa: BLE001 - show any parsing problem to the user
                st.error(f"Could not read this CSV: {error}")
                raw = None

            if raw is not None and not raw.empty:
                columns = list(raw.columns)
                lower = {c: str(c).lower() for c in columns}
                text_guess = [c for c in columns if any(k in lower[c] for k in ("title", "summary", "description", "desc", "detail", "body", "text", "subject", "comment"))]
                label_guess = next(
                    (c for c in columns if any(k in lower[c] for k in ("priority", "severity", "label", "urgency"))),
                    columns[-1],
                )

                section(f"Preview · {len(raw):,} rows, {len(columns)} columns", "#22D3EE")
                preview = raw.head(5).astype(str).apply(lambda col: col.str.slice(0, 80))
                head_html = "".join(f"<th>{esc(c)}</th>" for c in preview.columns)
                body_html = "".join(
                    "<tr>" + "".join(f"<td style='white-space:normal'>{esc(v)}</td>" for v in row) + "</tr>"
                    for row in preview.values
                )
                html(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head_html}</tr></thead><tbody>{body_html}</tbody></table></div>')

                c1, c2 = st.columns(2, gap="large")
                text_cols = c1.multiselect(
                    "Text columns the model reads", columns, default=text_guess or columns[:1]
                )
                label_col = c2.selectbox("Priority (label) column", columns, index=columns.index(label_guess))

                if text_cols and label_col not in text_cols:
                    data = prepare_data(raw, text_cols, label_col)
                    counts = data["label"].value_counts()

                    def urgency_guess(label):
                        name = label.lower()
                        order = ["blocker", "critical", "urgent", "highest", "p0", "p1", "high", "major",
                                 "p2", "medium", "normal", "moderate", "p3", "minor", "low", "p4", "trivial", "lowest"]
                        for i, word in enumerate(order):
                            if word in name:
                                return i
                        return len(order)

                    guessed_order = sorted(counts.index, key=urgency_guess)

                    d1, d2 = st.columns([1, 1.2], gap="large")
                    with d1:
                        dist_colors = dict(zip(guessed_order, rank_palette(len(guessed_order))))
                        html(
                            f"""<div class="panel" style="--c:#F97316"><div class="panel-title">Label distribution · {len(data):,} usable rows</div>
                            {bars({lab: int(counts[lab]) for lab in guessed_order}, lambda v: f"{v:,}", dist_colors)}</div>"""
                        )
                    with d2:
                        order = st.multiselect(
                            "Priority levels, most urgent first",
                            list(counts.index),
                            default=guessed_order,
                            help="Remove and re-add labels to change the order. The first label is treated as the most urgent.",
                        )
                        if len(counts) > 12:
                            st.warning(
                                f"The label column has {len(counts)} different values. "
                                "Check that you picked the priority column."
                            )

                    problems = check_data(data)
                    if set(order) != set(counts.index):
                        problems.append("Include every label in the priority order.")
                    for problem in problems:
                        st.error(problem)

                    dataset_name = getattr(uploaded, "name", "uploaded CSV")
                    html('<div style="height:.8rem"></div>')
                    if st.button("Train model on this data", type="primary", disabled=bool(problems)):
                        with st.spinner(f"Training on {len(data):,} issues…"):
                            new_bundle, new_metrics, report_df = train_model(data)
                        os.makedirs(MODELS_DIR, exist_ok=True)
                        joblib.dump(new_bundle, os.path.join(MODELS_DIR, CUSTOM_MODEL_FILE))
                        old_sla = dict(zip(CONFIG["labels"], CONFIG["sla_hours"]))
                        CONFIG.update(
                            {
                                "model_file": CUSTOM_MODEL_FILE,
                                "model_source": "custom",
                                "labels": order,
                                "sla_hours": [old_sla.get(lab, [24, 72, 168, 336, 720][min(i, 4)]) for i, lab in enumerate(order)],
                                "model_metrics": {
                                    **new_metrics,
                                    "dataset": dataset_name,
                                    "text_columns": text_cols,
                                    "label_column": label_col,
                                    "per_label": {
                                        lab: {
                                            "precision": round(float(report_df.loc[lab, "precision"]), 3),
                                            "recall": round(float(report_df.loc[lab, "recall"]), 3),
                                            "f1": round(float(report_df.loc[lab, "f1"]), 3),
                                            "examples": int(report_df.loc[lab, "examples"]),
                                        }
                                        for lab in order
                                        if lab in report_df.index
                                    },
                                },
                            }
                        )
                        save_config(CONFIG)
                        st.session_state.just_trained = True
                        st.rerun()
                elif label_col in text_cols:
                    st.error("The priority column cannot also be a text column.")

        if st.session_state.pop("just_trained", False):
            m = CONFIG["model_metrics"]
            st.success(
                f"New model trained on {m['rows']:,} issues and now active. "
                f"Accuracy {m['accuracy'] * 100:.1f}% · Macro F1 {m['macro_f1']:.3f} on a {m['test_rows']:,}-issue test split. "
                "Go to 3 · Active model to re-score existing issues."
            )

    # ---------------- Teams and targets ----------------
    with settings_tab:
        with st.form("workspace_form"):
            s1, s2 = st.columns(2, gap="large")
            ws_name = s1.text_input("Workspace name", value=CONFIG["workspace_name"])
            product = s2.text_input("Product", value=CONFIG["product_name"])
            teams_text = st.text_area(
                "Teams (one per line)", value="\n".join(TEAMS[1:]), height=150,
                help="Issues can be routed to these teams from the dashboard.",
            )
            html('<div class="sub-label" style="margin-top:.6rem">Response target (hours) for each priority level</div>')
            sla_cols = st.columns(max(len(PRIORITIES), 1))
            new_sla = [
                sla_cols[i].number_input(label, min_value=1, max_value=10000, value=int(CONFIG["sla_hours"][i]), step=1)
                for i, label in enumerate(PRIORITIES)
            ]
            if st.form_submit_button("Save settings", use_container_width=True):
                CONFIG.update(
                    {
                        "workspace_name": ws_name.strip() or "SmartIssue",
                        "product_name": product.strip() or "My product",
                        "teams": [t.strip() for t in teams_text.splitlines() if t.strip() and t.strip() != "Unassigned"],
                        "sla_hours": [int(v) for v in new_sla],
                    }
                )
                save_config(CONFIG)
                st.toast("Workspace settings saved")
                st.rerun()

    # ---------------- Active model ----------------
    with model_tab:
        m = CONFIG.get("model_metrics", {})
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            kpi("Source", "Custom" if CONFIG["model_source"] == "custom" else "Default", esc(str(m.get("dataset", "")))[:40], "#8B5CF6", "database")
        with a2:
            kpi("Accuracy", f"{m.get('accuracy', 0) * 100:.1f}%", "held-out test split", "#10B981", "target")
        with a3:
            kpi("Macro F1", f"{m.get('macro_f1', 0):.3f}", f"weighted {m.get('weighted_f1', 0):.3f}", "#F59E0B", "chart")
        with a4:
            kpi("Priority levels", len(PRIORITIES), " › ".join(PRIORITIES)[:40], "#EC4899", "layers")

        html('<div style="height:1rem"></div>')
        b1, b2 = st.columns(2, gap="large")
        with b1:
            html(
                """<div class="panel" style="--c:#3B82F6"><div class="panel-title">Re-score existing issues</div>
                <div class="meta">Run the active model over every saved issue and replace its predicted
                priority. Use this after training a new model.</div></div>"""
            )
            if st.button("Re-score all issues", use_container_width=True, disabled=issues_df.empty):
                with st.spinner("Re-scoring issues…"):
                    for r in issues_df.itertuples():
                        update_priority(int(r.id), predict_issue(f"{r.title} {r.description}")[0])
                st.toast(f"Re-scored {len(issues_df)} issues")
                st.rerun()
        with b2:
            html(
                """<div class="panel" style="--c:#94A3B8"><div class="panel-title">Default model</div>
                <div class="meta">Switch back to the original SmartIssue model trained on Mozilla Bugzilla
                reports (High / Medium / Low). Your custom model file stays in the models folder.</div></div>"""
            )
            if st.button(
                "Use default model", use_container_width=True, disabled=CONFIG["model_source"] == "default"
            ):
                save_config(reset_to_default_model(CONFIG))
                st.toast("Default model restored. Re-score issues to update their priorities.")
                st.rerun()


# ------------------------------------------------------------------
# Model card
# ------------------------------------------------------------------

else:

    m = CONFIG.get("model_metrics", {})

    if CONFIG["model_source"] == "default":
        page_header(
            "model",
            "Model card",
            "Model card",
            "How the default SmartIssue classifier was built, how well it performs and where it falls short.",
            pill("TF-IDF + Linear SVM", "#fff", plain=True) + pill("scikit-learn 1.6.1", "#fff", plain=True),
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi("Training records", "52,994", "Mozilla Bugzilla reports", "#3B82F6", "database")
        with k2:
            kpi("Validation accuracy", "70.45%", "Held-out validation set", "#10B981", "target")
        with k3:
            kpi("Macro F1", "0.5596", "Weighted F1 0.700", "#F59E0B", "chart")
        with k4:
            kpi("Models compared", "8", "Linear SVM selected", "#EC4899", "layers")

        section("Pipeline", "#A78BFA")
        steps = [
            ("Data", "ISEC SDC 2025: historical Mozilla Bugzilla issue reports. 42 conflicting labels removed.", "#06B6D4"),
            ("Labels", "Five original levels grouped into three: 0–1 High, 2 Medium, 3–4 Low.", "#3B82F6"),
            ("Leakage control", "Only title and description are used. Status and resolution are excluded.", "#8B5CF6"),
            ("Features", "TF-IDF with up to 30,000 features, unigrams and bigrams.", "#EC4899"),
            ("Classifier", "LinearSVC with C = 0.1 and balanced class weights.", "#F97316"),
        ]
        cols = st.columns(len(steps))
        for i, (col, (name, text, color)) in enumerate(zip(cols, steps), start=1):
            with col:
                html(
                    f"""
                    <div class="step-card" style="--c:{color}">
                        <span class="step-num">STEP {i:02d}</span>
                        <div class="step-title">{name}</div>
                        <div class="step-text">{text}</div>
                    </div>
                    """
                )

        left, mid = st.columns([1.3, 1], gap="large")
        with left:
            section("Model comparison", "#34D399")
            comparison = [
                ("Linear SVM (selected)", "0.705", "0.560", "0.700"),
                ("Complement Naive Bayes", "0.690", "0.504", "0.674"),
                ("Random Forest", "0.685", "0.517", "0.669"),
            ]
            body = "".join(
                f'<tr class="{"best" if i == 0 else ""}"><td>{name}</td>'
                f'<td class="num">{a}</td><td class="num">{mf}</td><td class="num">{wf}</td></tr>'
                for i, (name, a, mf, wf) in enumerate(comparison)
            )
            html(
                f"""
                <div class="tbl-wrap"><table class="tbl">
                    <thead><tr><th>Model (TF-IDF)</th><th>Accuracy</th><th>Macro F1</th><th>Weighted F1</th></tr></thead>
                    <tbody>{body}</tbody>
                </table></div>
                """
            )
            st.caption("Logistic Regression, XGBoost, LightGBM, CatBoost and an MLP classifier were also evaluated.")
        with mid:
            section("Class distribution", "#F97316")
            dist = {"High": 34.64, "Medium": 58.79, "Low": 6.58}
            html(
                f"""<div class="panel" style="--c:#F97316">
                {bars(dist, lambda v: f"{v:.1f}%", {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}, scale=100)}
                <div class="meta" style="margin-top:.7rem">Medium is the majority class; Low is only about 6.6%.</div></div>"""
            )
        if True:
            section("Intended use and limitations", "#FBBF24")
            html(
                """
                <div class="panel" style="--c:#F59E0B">
                    <div class="limit-row"><span class="dot" style="--c:#34D399"></span>
                        <span>Built to <b class="accent" style="--c:#10B981">suggest</b> a priority and speed up triage; a developer makes the final decision.</span></div>
                    <div class="limit-row"><span class="dot" style="--c:#F87171"></span>
                        <span>Low-priority recognition is less reliable because Low has few training examples.</span></div>
                    <div class="limit-row"><span class="dot" style="--c:#60A5FA"></span>
                        <span>Learned from Mozilla Bugzilla reports; performance on other software domains is not yet established.
                        Train on your own issues in <b>Workspace setup</b>.</span></div>
                </div>
                """
            )

    else:
        page_header(
            "model",
            "Model card",
            "Model card · custom model",
            f"Trained on your workspace's own labelled issues ({esc(str(m.get('dataset', 'uploaded CSV')))}).",
            pill(f"Trained {m.get('trained_at', '')}", "#fff", plain=True),
        )
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi("Training rows", f"{m.get('rows', 0):,}", f"{m.get('test_rows', 0):,} held out for testing", "#3B82F6", "database")
        with k2:
            kpi("Accuracy", f"{m.get('accuracy', 0) * 100:.1f}%", "Held-out test split", "#10B981", "target")
        with k3:
            kpi("Macro F1", f"{m.get('macro_f1', 0):.3f}", f"Weighted F1 {m.get('weighted_f1', 0):.3f}", "#F59E0B", "chart")
        with k4:
            kpi("Priority levels", len(PRIORITIES), "Most urgent first", "#EC4899", "layers")

        section("Pipeline", "#A78BFA")
        steps = [
            ("Data", f"{m.get('rows', 0):,} labelled issues from {esc(str(m.get('dataset', 'your CSV')))}.", "#06B6D4"),
            ("Text", "Columns read: " + esc(", ".join(m.get("text_columns", []))) + ".", "#3B82F6"),
            ("Labels", "Priority column: " + esc(str(m.get("label_column", ""))) + ". Order: " + esc(" › ".join(PRIORITIES)) + ".", "#8B5CF6"),
            ("Features", "TF-IDF with up to 30,000 features, unigrams and bigrams.", "#EC4899"),
            ("Classifier", "LinearSVC with C = 0.1 and balanced class weights; 80/20 test split, then refit on all rows.", "#F97316"),
        ]
        cols = st.columns(len(steps))
        for i, (col, (name, text, color)) in enumerate(zip(cols, steps), start=1):
            with col:
                html(
                    f"""
                    <div class="step-card" style="--c:{color}">
                        <span class="step-num">STEP {i:02d}</span>
                        <div class="step-title">{name}</div>
                        <div class="step-text">{text}</div>
                    </div>
                    """
                )

        section("Results by priority level", "#34D399")
        per = m.get("per_label", {})
        body = "".join(
            f'<tr><td>{pill(lab, p_color(lab))}</td><td class="num">{v["precision"]:.3f}</td>'
            f'<td class="num">{v["recall"]:.3f}</td><td class="num">{v["f1"]:.3f}</td><td class="num">{v["examples"]:,}</td></tr>'
            for lab, v in per.items()
        )
        html(
            f"""
            <div class="tbl-wrap"><table class="tbl">
                <thead><tr><th>Priority</th><th>Precision</th><th>Recall</th><th>F1</th><th>Test examples</th></tr></thead>
                <tbody>{body}</tbody>
            </table></div>
            """
        )
        st.caption(
            "Precision: how often a predicted label is right. Recall: how many real issues of that "
            "label the model finds. Levels with few examples are usually weaker."
        )


# Keep the page address in step with the current view (see "State kept in the page address").
st.query_params.from_dict(current_params())

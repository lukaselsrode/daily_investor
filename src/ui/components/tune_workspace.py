"""Streamlit front end. Research services own the plans, rules and workers."""

import streamlit as st

from research.evolution.choices import (
    DEFAULT_EFFORT,
    DEFAULT_HISTORY,
    DEFAULT_PROFILE,
    EFFORT,
    PROFILES,
    STANDARD,
    coverage,
    history_options,
    result_text,
)
from research.evolution.service import api


def _genetic(key):
    presets = {k: (label, detail) for k, label, detail in PROFILES}
    for saved in api("presets")["items"]:
        if not saved.startswith("preview-"):
            presets[saved] = (f"Saved · {saved}", "Reuse saved settings under a fresh campaign ID.")
    name = st.selectbox(
        "Genetic preset", list(presets), format_func=lambda n: presets[n][0], key=key + "profile"
    )
    st.caption(presets[name][1])
    o = api("load", name=name)["options"].copy()
    k = key + name + "-"
    o["id"] = st.text_input(
        "Campaign name (optional)",
        key=k + "id",
        help="Letters, numbers, hyphens and underscores. Leave blank for an automatic ID.",
    )
    if name == "manual":
        path = st.text_input("YAML file or folder on this machine", key=k + "yaml")
        o["files"] = [path] if path.strip() else []
    basket = api("basket")["items"]
    if basket and st.checkbox(
        f"Add {len(basket)} selected archive founders",
        value=name == "continuity",
        key=k + "archive",
    ):
        o["archive"] = list(dict.fromkeys(o["archive"] + basket))
    if name == "continuity" and not basket:
        st.info("Choose founders in the terminal Genetic Archive first, or load a saved preset.")
    with st.expander("Population and compute"):
        seeds = st.text_input("Random seeds", ",".join(map(str, o["seeds"])), key=k + "seeds")
        try:
            o["seeds"] = [int(i.strip()) for i in seeds.split(",")]
        except ValueError:
            raise ValueError("Use comma-separated integer seeds.") from None
        for column, (field, label) in zip(
            st.columns(3),
            [("rounds", "Generations"), ("workers", "Workers"), ("limit", "Call limit")],
        ):
            o[field] = column.number_input(label, value=o[field], min_value=1, key=k + field)
    return o


def _history(key):
    st.subheader("Activity")
    st.button("Refresh status", key=key + "refresh")
    jobs = api("standard-status")["items"]
    campaigns = api("history")["items"]
    if not (jobs or campaigns):
        st.caption("No searches yet. Start by reviewing a plan.")
    for row in jobs:
        with st.expander("Standard · " + row["id"] + " · " + row["status"]):
            st.text(result_text(row))
    for row in campaigns:
        with st.expander("Genetic · " + row["id"] + " · " + row["status"]):
            if row.get("problem"):
                st.warning(row["problem"])
            if row.get("summary"):
                st.dataframe(row["summary"], hide_index=True)
            if row.get("stats"):
                st.json(row["stats"], expanded=False)
            if st.button("Open read-only dashboard", key=key + "watch" + row["id"]):
                st.link_button("View islands and family tree", api("browser", id=row["id"])["url"])


def _form(key):
    library = api("datasets")
    if not library["items"]:
        st.warning(
            "No eligible training history. Register a training-only snapshot before starting."
        )
        st.code(
            "PYTHONPATH=src .venv/bin/python scripts/evolution_dataset.py /path/to/snapshot --name corrected"
        )
        for error in library["excluded"]:
            st.caption(error)
        return
    route = st.radio("Choose a search", ["Standard", "Genetic"], horizontal=True, key=key + "route")
    genetic = route == "Genetic"
    if genetic:
        o = _genetic(key)
    else:
        st.caption(
            "Tune one group of settings against your current strategy. Compare on a later slice of the same history."
        )
        left, right = st.columns(2)
        group = left.selectbox(
            "What should change?",
            list(STANDARD),
            index=list(STANDARD).index(DEFAULT_PROFILE),
            format_func=STANDARD.get,
            key=key + "group",
        )
        effort = right.selectbox(
            "Search effort",
            list(EFFORT),
            index=list(EFFORT).index(DEFAULT_EFFORT),
            format_func=lambda x: EFFORT[x][0],
            key=key + "effort",
        )
        o = dict(profile=group, effort=effort)
    names = {k: title for k, title, _ in history_options(library)}
    default = o.get("dataset", DEFAULT_HISTORY)
    if default not in names:
        raise ValueError("Saved dataset is unavailable: " + default)
    name = st.selectbox(
        "Training history",
        list(names),
        index=list(names).index(default),
        format_func=names.get,
        key=key + "dataset-" + route + default,
    )
    o["dataset"] = name
    meta = next(p for p in library["items"] if name == "max" or p["name"] == name)
    st.info(coverage(meta).replace("\n", " · "))
    st.caption(
        f"Training cutoff: {library['cutoff']}. Later sessions excluded. Search effort never shortens the dataset."
    )
    if o.get("start") or o.get("end"):
        st.warning(
            f"Preset narrows the above calendar: {o.get('start') or 'first session'} to {o.get('end') or 'last session'}."
        )
    for error in library["excluded"]:
        st.caption("Excluded: " + error)
    state = key + "preview"
    if st.session_state.get(state, {}).get("inputs") != (route, o):
        st.session_state.pop(state, None)
    if st.button("Review plan", type="primary", key=key + "review"):
        plan = api("plan", options=o) if genetic else api("standard", **o)
        st.session_state[state] = dict(inputs=(route, o), plan=plan)
    if state not in st.session_state:
        return
    plan = st.session_state[state]["plan"]
    if genetic:
        forecast = plan["forecast"]
        st.write(
            f"**{plan['id']}** · {forecast['slots']} proposals · up to {forecast['upper']} calls before retries · hard limit {forecast['limit']}"
        )
        st.text(coverage(plan["context"]["panel"]))
        with st.expander("Founders and exact settings"):
            st.json(plan["founders"], expanded=False)
        for notice in plan["warnings"]:
            st.caption(notice)
    else:
        st.text(plan["summary"])
        st.caption(", ".join(plan["parameters"]))
    with st.expander("Equivalent terminal command"):
        st.code(plan["command"], language="bash")
    from research.evolution.planning import budget_warning

    risk = budget_warning(plan["forecast"]) if genetic else ""
    if risk:
        st.warning(risk)
        if not st.checkbox(
            "I accept that this search may stop partway through",
            key=key + "partial-" + plan["signature"],
        ):
            return
    if st.button("Start reviewed search", key=key + "go-" + plan["signature"]):
        if genetic:
            job = api(
                "run",
                options=plan["options"],
                expected=plan["signature"],
                detach=True,
                allow_partial=bool(risk),
            )
        else:
            job = api("standard", expected=plan["signature"], **plan["options"])
        st.session_state.pop(state, None)
        st.success(
            f"Started {job['id']}. Safe to leave this page; refresh Activity to check progress."
        )


def render(key="tuning-"):
    st.subheader("Auto-tune")
    st.caption(
        "Research only · Reviewing is free. Launching uses local compute and never applies settings."
    )
    try:
        _form(key)
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))
    try:
        _history(key)
    except (ValueError, RuntimeError, OSError) as exc:
        st.error(str(exc))

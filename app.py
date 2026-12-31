"""Streamlit dashboard for your Multi-Agent AI Research System.

Place this file beside pipeline.py, agents.py, tools.py and .env.
In pipeline.py, put the terminal input()/research_pipeline() calls under
if __name__ == "__main__": so importing the module does not launch a run.

Requires the callback-enabled research_pipeline(topic, callback=None).
Run: python -m streamlit run app.py
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime
from urllib.parse import urlparse

import streamlit as st

st.set_page_config(page_title="Research Studio", page_icon="🔎", layout="wide")

STAGES = [
    ("search_result", "Search", "Agent", "Tavily Search", "Research topic", "Search results and URLs"),
    ("reader_result", "Reader", "Agent", "BeautifulSoup · Tavily Extract", "Topic + search results", "Extracted webpage content"),
    ("initial_report", "Writer", "Chain", "Prompt → LLM → parser", "Topic + combined research", "Initial research report"),
    ("critic_report", "Critic", "Chain", "Evidence-based review", "Topic + research + initial report", "Score, strengths and areas to improve"),
    ("final_report", "Final draft", "Chain", "Feedback-driven revision", "Topic + research + draft + critic", "Final research report"),
]

CALLBACK_KEYS = {
    "Search Agent": "search_result",
    "Reader Agent": "reader_result",
    "Writer Chain": "initial_report",
    "Critic Chain": "critic_report",
    "Final Chain": "final_report",
}


def new_stage_progress():
    return {
        key: {"status": "waiting", "started": None, "seconds": None}
        for key, *_ in STAGES
    }


def record_event(result, progress, stage, status, output, now):
    """Translate pipeline callback events into dashboard state."""
    key = CALLBACK_KEYS[stage]
    entry = progress[key]
    if status == "running":
        entry.update(status="running", started=now, seconds=None)
        result.pop(key, None)
    elif status == "completed":
        started = entry["started"]
        entry.update(status="completed", seconds=now - started if started is not None else None)
        result[key] = output
    else:
        raise ValueError(f"Unknown pipeline callback status: {status}")


def as_text(value):
    """Display the returned data without making additional model or tool calls."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def combined_research(result):
    return (
        "Search Results: " + as_text(result.get("search_result", ""))
        + "\nDetailed Scraped Content: " + as_text(result.get("reader_result", ""))
    )


def discovered_urls(result):
    seen = []
    for match in re.findall(r"https?://[^\s<>\[\]\"']+", combined_research(result)):
        url = match.rstrip(".,;:)")
        if urlparse(url).netloc and url not in seen:
            seen.append(url)
    return seen


def critic_score(result):
    review = as_text(result.get("critic_report", "")).replace("*", "")
    match = re.search(r"Score\s*:\s*(\d+(?:\.\d+)?)\s*/\s*10", review, re.I)
    return f"{match.group(1)}/10" if match else "—"


def format_duration(seconds):
    if seconds >= 60:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    return f"{seconds:.1f}s"


def run_research(topic, callback):
    """Only entry point for research: the existing pipeline function."""
    from pipeline import research_pipeline

    result = research_pipeline(topic, callback=callback)
    if not isinstance(result, dict):
        raise TypeError("research_pipeline() must return a dictionary.")
    return result


def overview(result, status, seconds, progress):
    # A completed callback advances the progress bar by one stage.
    complete = sum(entry["status"] == "completed" for entry in progress.values())
    cols = st.columns(4)
    cols[0].metric("Stages completed", f"{complete}/5")
    cols[1].metric("Discovered URLs", len(discovered_urls(result)))
    cols[2].metric("Critic score", critic_score(result))
    cols[3].metric("Elapsed", format_duration(seconds) if status != "Idle" else "—")
    st.progress(complete / len(STAGES), text=f"{complete * 20}% · {complete} of 5 stages completed")
    cards = st.columns(5)
    for col, stage in zip(cards, STAGES):
        key, name, kind, detail, _, _ = stage
        entry = progress[key]
        with col:
            with st.container(border=True):
                st.caption(kind)
                st.subheader(name)
                st.caption(detail)
                if entry["status"] == "completed":
                    st.success("Completed")
                elif entry["status"] == "running":
                    st.info("Running")
                elif entry["status"] == "failed":
                    st.error("Failed")
                else:
                    st.caption("Waiting")
                if entry["seconds"] is not None:
                    st.caption(format_duration(entry["seconds"]))


def live_outputs(result, progress):
    """Non-interactive previews, safe to redraw on each callback."""
    st.subheader("Live stage outputs")
    for key, name, *_ in STAGES:
        if progress[key]["status"] == "completed" and key in result:
            with st.expander(f"{name} — completed", expanded=False):
                value = as_text(result[key])
                if key in ("search_result", "reader_result"):
                    st.text(value)
                else:
                    st.markdown(value)
    active = next((name for key, name, *_ in STAGES
                   if progress[key]["status"] == "running"), None)
    if active:
        st.info(f"{active} is working…")
    elif not result:
        st.caption("Waiting for the first callback.")


def show_outputs(result, run_id):
    tabs = st.tabs(["Search", "Reader", "Writer", "Critic", "Final draft"])
    for tab, stage in zip(tabs, STAGES):
        key, name, kind, detail, stage_input, stage_output = stage
        with tab:
            st.subheader(f"{name} output")
            st.caption(f"{kind} · {detail}")
            st.write("**Input:**", stage_input)
            st.write("**Output:**", stage_output)
            if key not in result or result[key] is None:
                st.info("No output returned for this stage yet.")
                continue
            value = as_text(result[key])
            st.caption(f"{len(value):,} characters · {len(value.split()):,} words")
            if key in ("search_result", "reader_result"):
                st.text_area("Returned content", value=value, height=350,
                             disabled=True, key=f"output_{run_id}_{key}")
            else:
                st.markdown(value, unsafe_allow_html=False)
                with st.expander("Raw text"):
                    st.text(value)
            st.download_button(
                f"Download {name.lower()} output", value,
                file_name=f"{key}.md", mime="text/markdown", key=f"download_{key}"
            )


def main():
    defaults = {"result": {}, "topic": "", "run_status": "Idle", "elapsed": 0.0,
                "timestamp": None, "run_id": 0, "stage_progress": new_stage_progress()}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    with st.sidebar:
        st.header("Research Studio")
        st.caption("Multi-agent AI research system")
        st.divider()
        st.markdown("**Model**")
        st.code("openai:gpt-6-luna", language=None)
        st.markdown("**Tools**")
        st.write("Tavily Search · BeautifulSoup · Tavily Extract")
        st.divider()
        st.markdown("**Pipeline structure**")
        for index, stage in enumerate(STAGES, 1):
            _, name, kind, detail, stage_input, stage_output = stage
            with st.expander(f"{index}. {name} · {kind}"):
                st.caption(detail)
                st.write("**Input:**", stage_input)
                st.write("**Output:**", stage_output)
        st.divider()
        if st.button("Clear results", use_container_width=True):
            next_id = st.session_state.run_id + 1
            for key, value in defaults.items():
                st.session_state[key] = value
            st.session_state.run_id = next_id
            st.rerun()

    st.title("Research Studio")
    st.caption("Multi-Agent AI Research System")
    st.write("Search, read, write, critique and refine a research report.")

    with st.form("research_form"):
        topic = st.text_input("Research topic",
                              placeholder="e.g. AI applications in predictive maintenance")
        submitted = st.form_submit_button("Run research", type="primary", use_container_width=True)

    if submitted and not topic.strip():
        st.warning("Enter a research topic first.")
        submitted = False

    if submitted:
        st.session_state.result = {}
        st.session_state.stage_progress = new_stage_progress()
        st.session_state.topic = topic.strip()
        st.session_state.run_status = "Running"
        st.session_state.elapsed = 0.0
        st.session_state.timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        st.session_state.run_id += 1

    st.subheader("Pipeline overview")
    if st.session_state.topic:
        st.write("**Topic:**", st.session_state.topic)
        st.caption(f"Run started · {st.session_state.timestamp}")
    overview_area = st.empty()
    live_area = st.empty()

    def refresh_overview():
        with overview_area.container():
            overview(st.session_state.result, st.session_state.run_status,
                     st.session_state.elapsed, st.session_state.stage_progress)

    refresh_overview()
    if submitted:
        started = time.perf_counter()

        def update_dashboard(stage, status, output):
            # The pipeline calls this on the same thread before and after each stage.
            now = time.perf_counter()
            record_event(st.session_state.result, st.session_state.stage_progress,
                         stage, status, output, now)
            st.session_state.elapsed = now - started
            refresh_overview()
            with live_area.container():
                live_outputs(st.session_state.result, st.session_state.stage_progress)

        try:
            with st.spinner("Running research pipeline…"):
                # Exactly one pipeline invocation; no duplicated agents or chains.
                result = run_research(st.session_state.topic, callback=update_dashboard)
                # The final returned dictionary is authoritative.
                st.session_state.result = result
                st.session_state.run_status = "Completed"
        except Exception as exc:
            st.session_state.run_status = "Failed"
            now = time.perf_counter()
            for entry in st.session_state.stage_progress.values():
                if entry["status"] == "running":
                    entry["status"] = "failed"
                    if entry["started"] is not None:
                        entry["seconds"] = now - entry["started"]
            # Completed callback outputs remain available even if a later stage fails.
            print(f"Research pipeline failed: {type(exc).__name__}")
            st.error(f"Research failed ({type(exc).__name__}). Check your terminal and pipeline.py.")
        finally:
            st.session_state.elapsed = time.perf_counter() - started
            refresh_overview()
            live_area.empty()

    result = st.session_state.result
    if st.session_state.run_status == "Completed":
        missing = [name for key, name, *_ in STAGES if key not in result or result[key] is None]
        if missing:
            st.warning("Pipeline returned, but these stage outputs are missing: " + ", ".join(missing))
        else:
            st.success("All five stage outputs received.")
    elif st.session_state.run_status == "Failed" and not submitted:
        st.error("The previous pipeline run failed. Submit a new topic to retry.")

    final = as_text(result.get("final_report"))
    if final:
        st.subheader("Final research report")
        with st.container(border=True):
            st.markdown(final, unsafe_allow_html=False)
        filename = re.sub(r"[^a-zA-Z0-9]+", "-", st.session_state.topic).strip("-")[:60] or "research"
        c1, c2 = st.columns(2)
        c1.download_button("Download report (.md)", final, file_name=f"{filename}.md",
                           mime="text/markdown", use_container_width=True)
        c2.download_button("Download all outputs (.json)", as_text(result),
                           file_name=f"{filename}-outputs.json", mime="application/json",
                           use_container_width=True)

    st.subheader("Stage details")
    # Give text-area widgets fresh identities when a new run returns, so older text cannot persist.
    show_outputs(result, st.session_state.run_id)


if __name__ == "__main__":
    main()
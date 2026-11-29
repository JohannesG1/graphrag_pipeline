"""Streamlit-Oberflaeche: Dokumente hochladen, Lauf starten, Ontologie herunterladen."""

from __future__ import annotations

import os
import time

import requests
import streamlit as st

API_BASE = os.getenv("ONTOLOGY_API_BASE", "http://localhost:8100").rstrip("/")

st.set_page_config(page_title="Ontology Learning", layout="wide")
st.title("Ontologie aus Dokumenten")


def api(path: str) -> str:
    return f"{API_BASE}{path}"


tab_start, tab_runs = st.tabs(["Neuer Lauf", "Laeufe"])

with tab_start:
    try:
        profiles = requests.get(api("/profiles"), timeout=10).json()
    except Exception as error:
        st.error(f"Service nicht erreichbar unter {API_BASE}: {error}")
        profiles = {}

    if profiles:
        left, right = st.columns([2, 1])
        with right:
            profile = st.selectbox("Profil", sorted(profiles))
            st.caption("Oberklassen dieses Profils")
            for item in profiles[profile]:
                st.markdown(f"**{item['label']}** — {item['description']}")

        with left:
            name = st.text_input("Name der Modulontologie", placeholder="Finanzbuchhaltung")
            uploads = st.file_uploader(
                "Dokumente", accept_multiple_files=True,
                type=["txt", "md", "pdf", "json", "jsonl"],
            )
            with st.expander("Parameter"):
                chunk_size = st.number_input("Chunkgroesse in Woertern", 200, 2000, 700, 50)
                st.caption("Wirkt nur auf Fliesstext; ein Abschnitt unter dieser Laenge bleibt ein Chunk.")
                min_support = st.number_input("Mindestbelege je Klasse", 1, 10, 1)
                max_relation_chunks = st.number_input(
                    "Chunks fuer die Relationsstufe (0 = alle)", 0, 100000, 0, 50
                )
                workers = st.number_input("Parallele LLM-Aufrufe", 1, 64, 8)
                run_reasoner = st.checkbox("Reasoner zuschalten (braucht Java)", value=False)

            if st.button("Lauf starten", type="primary", disabled=not (name and uploads)):
                files = [("files", (item.name, item.getvalue())) for item in uploads]
                stored = requests.post(api("/documents"), files=files, timeout=600).json()
                payload = {
                    "name": name,
                    "profile": profile,
                    "documents": stored["documents"],
                    "chunk_size": int(chunk_size),
                    "min_support": int(min_support),
                    "max_relation_chunks": int(max_relation_chunks) or None,
                    "workers": int(workers),
                    "run_reasoner": bool(run_reasoner),
                }
                started = requests.post(api("/runs"), json=payload, timeout=60).json()
                st.session_state["run_id"] = started["run_id"]
                st.success(f"Lauf {started['run_id']} gestartet")

with tab_runs:
    try:
        runs = requests.get(api("/runs"), timeout=10).json()
    except Exception as error:
        st.error(f"Service nicht erreichbar: {error}")
        runs = []

    if not runs:
        st.info("Noch keine Laeufe vorhanden.")
    else:
        options = [item["run_id"] for item in runs]
        default = options.index(st.session_state["run_id"]) if st.session_state.get("run_id") in options else 0
        selected = st.selectbox("Lauf", options, index=default)
        detail = requests.get(api(f"/runs/{selected}"), timeout=30).json()
        manifest = detail["manifest"]

        st.caption(f"{manifest['name']} · Profil {manifest['profile']} · Modell {manifest['llm_model']}")
        st.write(f"**Status:** {detail['state']}")
        stages = manifest["stages"]
        columns = st.columns(len(stages))
        for column, (stage, state) in zip(columns, stages.items()):
            column.metric(stage, state["items"], "fertig" if state["done"] else "offen")

        validation = detail.get("validation")
        if validation:
            st.subheader("Validierung")
            st.write(
                f"{validation['class_count']} Klassen · {validation['property_count']} Properties · "
                f"{validation['triple_count']} Tripel"
            )
            for finding in validation["findings"]:
                render = st.error if finding["severity"] == "error" else st.warning
                render(f"{finding['code']}: {finding['message']}")

        if manifest["stages"]["serialize"]["done"]:
            turtle = requests.get(api(f"/runs/{selected}/ontology.ttl"), timeout=60)
            st.download_button(
                "ontology.ttl herunterladen", turtle.content, file_name=f"{selected}.ttl",
                mime="text/turtle",
            )
            with st.expander("Vorschau"):
                st.code(requests.get(api(f"/runs/{selected}/preview"), timeout=30).text, language="turtle")

        if not manifest["finished"]:
            if st.button("Fortsetzen"):
                requests.post(api(f"/runs/{selected}/resume"), timeout=30)
                st.info("Fortsetzung angestossen")
            if st.button("Status aktualisieren"):
                time.sleep(1)
                st.rerun()

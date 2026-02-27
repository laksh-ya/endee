"""
RepoSage — Streamlit UI

A professional interface for ingesting codebases and chatting with them
via semantic search (Endee) + LLM.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time

from dotenv import load_dotenv
load_dotenv()  # load .env from cwd (reposage/.env)

import streamlit as st

# Ensure the reposage directory is on the import path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from endee_client import EndeeClient
from ingester import IngestionProgress, ingest
from llm import PROVIDERS, LLMConfig, ask_llm
from searcher import retrieve_context, search

# ---------------------------------------------------------------
# Page config
# ---------------------------------------------------------------

st.set_page_config(
    page_title="RepoSage",
    page_icon="RS",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------
# Custom CSS — clean, professional, no emoji overload
# ---------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #fafafa;
    }
    @media (prefers-color-scheme: dark) {
        section[data-testid="stSidebar"] {
            background-color: #0e1117;
        }
    }
    /* Source reference cards */
    .source-card {
        border-left: 3px solid #6366f1;
        padding: 0.55rem 0.85rem;
        margin: 0.3rem 0;
        font-size: 0.82rem;
        background: #f8f8fc;
        border-radius: 0 6px 6px 0;
        color: #333;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .source-card a {
        color: #6366f1;
        text-decoration: none;
        font-weight: 500;
        word-break: break-all;
    }
    .source-card a:hover {
        text-decoration: underline;
    }
    .source-card .score {
        color: #888;
        font-size: 0.75rem;
        white-space: nowrap;
    }
    @media (prefers-color-scheme: dark) {
        .source-card {
            background: #1a1c24;
            color: #d1d5db;
        }
        .source-card a { color: #818cf8; }
        .source-card .score { color: #6b7280; }
    }
    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-ok { background: #d1fae5; color: #065f46; }
    .status-err { background: #fee2e2; color: #991b1b; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------

_defaults = {
    "index_name": None,
    "repo_name": None,
    "repo_url": None,
    "repo_branch": "main",
    "messages": [],
    "ingesting": False,
    "endee_ok": False,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------
# Helper: check Endee connectivity
# ---------------------------------------------------------------

ENDEE_URL = os.environ.get("ENDEE_URL", "http://localhost:8080/api/v1")


def check_endee() -> bool:
    try:
        EndeeClient(base_url=ENDEE_URL).health()
        return True
    except Exception:
        return False


def _github_file_url(file_path: str) -> str | None:
    """Build a GitHub blob URL for a file path, or return None."""
    url = st.session_state.get("repo_url", "") or ""
    if not url or file_path.startswith("http"):
        return file_path if file_path.startswith("http") else None
    # Normalize: https://github.com/user/repo(.git) → base
    base = url.rstrip("/").removesuffix(".git")
    if "github.com" not in base:
        return None
    branch = st.session_state.get("repo_branch", "main")
    return f"{base}/blob/{branch}/{file_path}"


def _detect_default_branch(repo_url: str) -> str:
    """Query GitHub API for the repo's default branch. Falls back to 'main'."""
    import re as _re, requests as _req
    try:
        cleaned = repo_url.rstrip("/").removesuffix(".git")
        m = _re.search(r"github\.com/([^/]+/[^/]+)", cleaned)
        if not m:
            return "main"
        resp = _req.get(f"https://api.github.com/repos/{m.group(1)}", timeout=5)
        if resp.status_code == 200:
            return resp.json().get("default_branch", "main")
    except Exception:
        pass
    return "main"


# Unicode superscript digits 1-9
_SUPERSCRIPTS = "¹²³⁴⁵⁶⁷⁸⁹"


def _render_source_card(file_path: str, score: float, index: int = 0) -> str:
    """Return a numbered source line with a clickable link."""
    link_url = _github_file_url(file_path)
    sup = _SUPERSCRIPTS[index - 1] if 1 <= index <= 9 else f"{index}."
    prefix = f"**{sup}** "
    if link_url:
        return f"{prefix}[{file_path}]({link_url}) &nbsp; `{score:.3f}`"
    else:
        return f"{prefix}**{file_path}** &nbsp; `{score:.3f}`"


def _linkify_superscripts(text: str, sources: list[dict]) -> str:
    """Replace bare Unicode superscript digits with clickable markdown links.

    Valid citations (those with a matching source) become clickable links.
    Invalid citations (hallucinated numbers beyond the source count) are
    silently removed so users never see orphan superscripts.
    """
    import re as _re

    n = len(sources)

    # First pass — linkify valid superscripts (¹ … up to n)
    for i, src in enumerate(sources):
        if i >= 9:
            break
        sup = _SUPERSCRIPTS[i]
        url = _github_file_url(src["file"])
        if url:
            text = text.replace(sup, f"[{sup}]({url})")
        # If no GitHub URL, leave the bare superscript as-is (still valid)

    # Second pass — strip any remaining bare superscript digits that have
    # no corresponding source (LLM hallucinated them).
    invalid_sups = _SUPERSCRIPTS[n:]  # e.g. if 4 sources, strip ⁵⁶⁷⁸⁹
    if invalid_sups:
        # Remove them (and optional trailing space/comma/period cleanup)
        pattern = f"[{_re.escape(invalid_sups)}]+"
        text = _re.sub(pattern, "", text)

    return text


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------

with st.sidebar:
    st.markdown("## RepoSage")
    st.caption("Chat with any codebase.")

    # Endee status
    endee_ok = check_endee()
    st.session_state.endee_ok = endee_ok
    if endee_ok:
        st.markdown('<span class="status-badge status-ok">Endee connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-err">Endee offline</span>', unsafe_allow_html=True)
        st.info("Start Endee with `docker-compose up` from the repo root.")

    st.markdown("---")

    # ---- LLM settings ----
    st.markdown("### LLM Provider")

    provider = st.selectbox("Provider", list(PROVIDERS.keys()), index=0)
    prov_info = PROVIDERS[provider]

    default_model = prov_info["default_model"]
    model_name = st.text_input("Model", value=default_model)

    api_key = ""
    if prov_info["env_key"]:
        env_val = os.environ.get(prov_info["env_key"], "")
        api_key = st.text_input(
            "API Key",
            value=env_val,
            type="password",
            help=f"Or set {prov_info['env_key']} env var.",
        )

    llm_cfg = LLMConfig(
        provider=provider,
        model=model_name,
        api_key=api_key,
    )

    st.markdown("---")

    # ---- Ingestion inputs ----
    st.markdown("### Ingest a Repository")

    repo_url = st.text_input("GitHub URL", placeholder="https://github.com/user/repo")

    # Keep repo_url / branch in sync from sidebar input (so links work without re-ingesting)
    if repo_url and "github.com" in repo_url:
        if st.session_state.get("repo_url") != repo_url:
            st.session_state.repo_url = repo_url
            st.session_state.repo_branch = _detect_default_branch(repo_url)

    docs_url = st.text_input("Docs URL (optional)", placeholder="https://docs.example.com")

    # File / ZIP upload
    uploaded = st.file_uploader(
        "Or upload files / ZIP",
        type=["zip", "py", "js", "ts", "java", "go", "rs", "rb", "c", "cpp", "h",
              "md", "txt", "rst", "yaml", "yml", "toml", "json"],
        accept_multiple_files=True,
    )

    ingest_btn = st.button("Ingest", use_container_width=True, disabled=not endee_ok)

    # ---- Previously indexed ----
    if endee_ok:
        try:
            indexes = EndeeClient(base_url=ENDEE_URL).list_indexes()
            rs_indexes = [idx["name"] for idx in indexes if idx.get("name", "").startswith("reposage-")]
        except Exception:
            rs_indexes = []

        if rs_indexes:
            st.markdown("---")
            st.markdown("### Indexed Repositories")
            selected = st.selectbox(
                "Switch index",
                rs_indexes,
                index=rs_indexes.index(st.session_state.index_name) if st.session_state.index_name in rs_indexes else 0,
            )
            if selected != st.session_state.index_name:
                st.session_state.index_name = selected
                st.session_state.repo_name = selected.replace("reposage-", "", 1)
                st.session_state.messages = []

    # ---- Search filter ----
    st.markdown("---")
    st.markdown("### Search Settings")
    source_options = {"Both code and docs": None, "Code only": "code", "Docs only": "docs"}
    source_label = st.radio("Search scope", list(source_options.keys()), index=0)
    source_filter = source_options[source_label]
    top_k = st.slider("Results to retrieve", 3, 20, 8)

# ---------------------------------------------------------------
# Ingestion handler
# ---------------------------------------------------------------

if ingest_btn:
    if not repo_url and not uploaded:
        st.sidebar.error("Provide a GitHub URL or upload files.")
    else:
        progress_bar = st.progress(0, text="Starting ingestion...")
        status_text = st.empty()

        prog = IngestionProgress()

        # Build kwargs
        kwargs: dict = {
            "endee_url": ENDEE_URL,
            "progress": prog,
        }
        if repo_url:
            kwargs["repo_url"] = repo_url
        if docs_url:
            kwargs["docs_url"] = docs_url

        # Handle uploads
        if uploaded:
            tmp_dir = tempfile.mkdtemp(prefix="reposage_upload_")
            for f in uploaded:
                if f.name.endswith(".zip"):
                    kwargs["zip_data"] = f.read()
                else:
                    path = os.path.join(tmp_dir, f.name)
                    with open(path, "wb") as fh:
                        fh.write(f.getbuffer())
            if "zip_data" not in kwargs and tmp_dir:
                kwargs["local_path"] = tmp_dir

        try:
            idx = ingest(**kwargs)
            st.session_state.index_name = idx
            st.session_state.repo_name = idx.replace("reposage-", "", 1)
            st.session_state.repo_url = repo_url or ""
            if repo_url and "github.com" in repo_url:
                st.session_state.repo_branch = _detect_default_branch(repo_url)
            else:
                st.session_state.repo_branch = "main"
            st.session_state.messages = []
            progress_bar.progress(100, text="Ingestion complete.")
            status_text.success(f"Indexed into **{idx}**")
        except Exception as e:
            progress_bar.empty()
            status_text.error(f"Ingestion failed: {e}")

# ---------------------------------------------------------------
# Main area — Chat
# ---------------------------------------------------------------

if not st.session_state.index_name:
    st.markdown(
        """
        # RepoSage

        Ingest a GitHub repository (or upload files) from the sidebar, then ask questions
        about the codebase in plain English.

        **How it works:**
        1. Code and documentation are split into chunks and embedded into vectors.
        2. Vectors are stored in **Endee**, a high-performance vector database.
        3. Your questions are semantically matched against those vectors.
        4. The most relevant chunks are sent to an LLM to generate a grounded answer.
        """,
    )
    st.stop()

# Header
st.markdown(f"## {st.session_state.repo_name}")
st.caption(f"Index: {st.session_state.index_name}")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(_render_source_card(src["file"], src["score"], i))

# Chat input
if prompt := st.chat_input("Ask about the codebase..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve & answer
    with st.chat_message("assistant"):
        with st.spinner("Searching codebase..."):
            try:
                context = retrieve_context(
                    prompt,
                    st.session_state.index_name,
                    k=top_k,
                    source_filter=source_filter,
                    endee_url=ENDEE_URL,
                )
            except Exception as e:
                st.error(f"Search failed: {e}")
                context = []

        if not context:
            answer = "No relevant results found. Try rephrasing or broadening your question."
            sources_display = []
        else:
            # Build a file_map: unique file_path → 1-based index.
            # This ensures the LLM's [N] labels match the Sources list.
            file_map: dict[str, int] = {}
            sources_display: list[dict] = []
            for c in context:
                fp = c["metadata"]["file_path"]
                if fp not in file_map:
                    file_map[fp] = len(file_map) + 1
                    sources_display.append({"file": fp, "score": c.get("score", 0)})

            with st.spinner("Generating answer..."):
                answer = ask_llm(prompt, context, config=llm_cfg, file_map=file_map)

            # Make superscript citations clickable
            answer = _linkify_superscripts(answer, sources_display)

        st.markdown(answer)
        if sources_display:
            with st.expander("Sources", expanded=False):
                for i, src in enumerate(sources_display, 1):
                    st.markdown(_render_source_card(src["file"], src["score"], i))

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources_display}
        )

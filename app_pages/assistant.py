"""AI Assistant page — Conversational portal guide and evidence-grounded review QA."""

from __future__ import annotations

import uuid

import streamlit as st

from src.nlp.assistant_engine import (
    STARTER_SUGGESTIONS,
    AssistantContext,
    answer_assistant_query,
)
from src.ui.components import render_page_header
from src.ui.state import (
    get_cached_analyzer,
    load_eda_summary,
    load_eval_metrics,
)


def _reset_conversation() -> None:
    st.session_state.assistant_messages = []


render_page_header(
    title="AI assistant",
    subtitle=(
        "Ask about platform workflows, verified model benchmarks, bilingual slang handling, "
        "or insights from reviews you have analyzed in this session. Zero fabricated claims."
    ),
    badge_text="Evidence-grounded assistant",
    icon=":material/forum:",
)

selected_backend: str = st.session_state.selected_backend
aspect_threshold: float = float(st.session_state.aspect_threshold)

with st.container(horizontal=True, vertical_alignment="center"):
    has_live = st.session_state.get("last_live_payload") is not None
    has_batch = st.session_state.get("last_batch_payload") is not None
    st.caption(
        f"Active context: "
        f"{'Live review loaded' if has_live else 'No live review yet'} · "
        f"{'Batch CSV loaded' if has_batch else 'No batch CSV yet'}"
    )
    if st.session_state.assistant_messages:
        st.button(
            "Reset chat",
            icon=":material/refresh:",
            on_click=_reset_conversation,
            key="assistant_reset_btn",
        )

with st.expander("Frequently asked questions & quick guide", icon=":material/help:"):
    st.markdown(
        "- **How do I analyze a single review?** Open **Live Analyzer**, enter English, Bahasa Melayu, or Manglish text, and click **Analyze review**.\n"
        "- **Can I analyze a review right here in chat?** Yes — prefix any sentence with `Analyze:` (for example, `Analyze: The food was delicious, but the service was terrible.`).\n"
        "- **How does batch CSV analysis work?** Open **Batch Analyzer**, upload any UTF-8 `.csv` with a review text column, and click **Run batch analysis** to inspect charts and download annotated results.\n"
        "- **Does this assistant invent review insights?** Never. All answers cite `evaluation_metrics.json`, `eda_summary.json`, or the exact reviews analyzed in your current session."
    )

history: list[dict] = st.session_state.assistant_messages

# Render existing conversation messages
for msg in history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("steps"):
            with st.status(
                "Verified against platform evidence",
                type="compact",
                state="complete",
            ):
                for step in msg["steps"]:
                    with st.status(step["label"], type="step", state="complete"):
                        st.caption(step["detail"])

        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("pages"):
            with st.container(horizontal=True):
                for idx, (target_path, btn_label, btn_icon) in enumerate(msg["pages"]):
                    if st.button(
                        btn_label,
                        icon=btn_icon,
                        key=f"nav_{msg['id']}_{idx}",
                    ):
                        st.switch_page(target_path)

followup_slot = st.bottom.empty()
prompt = st.chat_input(
    placeholder="Ask about ReviewSense AI, your analyzed reviews, or type 'Analyze: ...'"
)

# Empty-state starter suggestion chips
if not history:
    starter_slot = st.empty()
    with starter_slot.container(border=True):
        st.markdown("**Suggested questions**")
        picked_starter = st.pills(
            "Starter questions",
            options=list(STARTER_SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="assistant_starter_pills",
        )
    if picked_starter:
        prompt = STARTER_SUGGESTIONS[picked_starter]
    if prompt:
        starter_slot.empty()
else:
    followups = history[-1].get("followups", {})
    if not prompt and followups:
        f_key = f"followup_{history[-1]['id']}"
        if picked_followup := st.session_state.get(f_key):
            prompt = followups[picked_followup]
        else:
            with followup_slot.container():
                st.pills(
                    "Follow-up questions",
                    options=list(followups.keys()),
                    label_visibility="collapsed",
                    key=f_key,
                )

if prompt:
    user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    history.append(user_msg)
    with st.chat_message("user"):
        st.markdown(prompt)

    ctx = AssistantContext(
        eda_summary=load_eda_summary(),
        eval_metrics=load_eval_metrics(),
        active_backend=selected_backend,
        aspect_threshold=aspect_threshold,
        last_live_payload=st.session_state.get("last_live_payload"),
        last_batch_payload=st.session_state.get("last_batch_payload"),
    )

    needs_inline_model = prompt.strip().lower().startswith(
        ("analyze:", "analyse:", "classify:", "test review:")
    )
    live_analyzer = (
        get_cached_analyzer(selected_backend) if needs_inline_model else None
    )

    reply = answer_assistant_query(prompt, ctx=ctx, analyzer=live_analyzer)
    asst_id = uuid.uuid4().hex
    history.append(
        {
            "id": asst_id,
            "role": "assistant",
            "content": reply.answer_markdown,
            "steps": reply.evidence_steps,
            "pages": reply.recommended_pages,
            "followups": reply.followups,
        }
    )
    st.rerun()

import streamlit as st

MOCK_ANSWER = (
    "A placebo is an inactive treatment used in research as a comparison. "
    "It helps researchers distinguish the effect of a treatment from other factors."
)
MOCK_RESPONSE = "This is a mock response to your question; no LLM is connected yet."
MOCK_CASES = {
    "green": {
        "label": "Green - low uncertainty",
        "badge": "Low estimated uncertainty",
        "color": "green",
        "metrics": ("0.18", "0.12", "0.09"),
        "question": "What is a placebo?",
    },
    "yellow": {
        "label": "Yellow - moderate uncertainty",
        "badge": "Moderate estimated uncertainty",
        "color": "yellow",
        "metrics": ("0.52", "0.31", "0.39"),
        "question": "What is a placebo?",
    },
    "red": {
        "label": "Red - high uncertainty",
        "badge": "High estimated uncertainty",
        "color": "red",
        "metrics": ("0.86", "0.44", "0.71"),
        "question": "What is a placebo?",
    },
    "blue": {
        "label": "Blue - outside medical scope",
        "badge": "Outside medical scope",
        "color": "blue",
        "metrics": None,
        "question": "Can you recommend a movie for tonight?",
    },
}

if "messages" not in st.session_state:
    st.session_state["messages"] = []


def reset_revealed_answers():
    for key in list(st.session_state.keys()):
        if key.startswith("answer_revealed_"):
            st.session_state[key] = False


def render_uncertainty_metrics(metrics):
    total, aleatoric, epistemic = st.columns(3)
    total.markdown(
        f"**Total uncertainty:** {metrics[0]}",
        help="A single overall estimate from the uncertainty calculation.",
    )
    aleatoric.markdown(
        f"**Aleatoric uncertainty:** {metrics[1]}",
        help="Uncertainty caused by ambiguity or noise in the input or data.",
    )
    epistemic.markdown(
        f"**Epistemic uncertainty:** {metrics[2]}",
        help="Uncertainty from limited model knowledge, often reflected in model disagreement.",
    )


def render_assessment_details(case_key):
    st.caption("Illustrative details only - no models were run.")
    st.markdown("**Uncertainty method**")
    st.write(
        "Placeholder: multiple model responses would be compared to estimate "
        "total, aleatoric, and epistemic uncertainty."
    )

    st.markdown("**Models and responses**")
    if case_key == "red":
        st.write("Model A and Model B disagreed substantially.")
        st.caption("Their answer text remains withheld in this case.")
    else:
        st.markdown(
            "**Model A**  \n"
            "A placebo is an inactive treatment used as a comparison in research."
        )
        st.markdown(
            "**Model B**  \n"
            "A placebo has no active treatment ingredient and can serve as a control."
        )

    st.markdown("**Verification**")
    st.caption(
        "Not independently verified. Agreement between models does not establish correctness."
    )


def render_answer_card(case_key, answer, card_id):
    case = MOCK_CASES[case_key]
    revealed_key = f"answer_revealed_{card_id}"
    answer_revealed = st.session_state.get(revealed_key, False)

    if case_key == "blue":
        with st.chat_message("assistant"):
            st.write(
                "I can't answer non-medical questions. I can help with medical questions."
            )
        return

    with st.container(border=True):
        st.badge(case["badge"], color=case["color"])

        if case["metrics"] is not None:
            render_uncertainty_metrics(case["metrics"])

        if case_key == "yellow" and not answer_revealed:
            st.write(
                "This answer may be incomplete or incorrect. For medical decisions, "
                "confirm with a clinician before relying on it."
            )
            if st.button(
                "Acknowledge uncertainty and show answer", key=f"ack_{card_id}"
            ):
                st.session_state[revealed_key] = True
                st.rerun()
        elif case_key == "red":
            st.markdown("**Answer withheld**")
            st.write(
                "The model responses were too uncertain to provide an answer. "
                "Please consult a medical professional for guidance."
            )
        elif case_key == "green":
            st.caption("RESPONSE")
            st.write(answer)
        elif case_key == "yellow" and answer_revealed:
            st.caption("RESPONSE (uncertainty acknowledged)")
            st.write(answer)

    if case_key in ("green", "red") or (case_key == "yellow" and answer_revealed):
        with st.expander("How was this assessed?"):
            render_assessment_details(case_key)


def render_chat(selected_case):
    messages = st.session_state["messages"]
    if not messages:
        with st.chat_message("user"):
            st.markdown(MOCK_CASES[selected_case]["question"])
        render_answer_card(selected_case, MOCK_ANSWER, "preview")
    else:
        for index, message in enumerate(messages):
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(message["content"])
            else:
                render_answer_card(
                    selected_case, message["content"], f"message_{index}"
                )

    if prompt := st.chat_input("Ask a medical question..."):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        st.session_state["messages"].append(
            {"role": "assistant", "content": MOCK_RESPONSE}
        )
        st.rerun()


st.title("Medical Q&A")
st.caption("Prototype - sample responses and scores.")

selected_case = st.sidebar.selectbox(
    "Preview case",
    options=list(MOCK_CASES),
    format_func=lambda case_key: MOCK_CASES[case_key]["label"],
    key="mock_case",
    on_change=reset_revealed_answers,
)
st.sidebar.caption(
    "The selected outcome applies to all cards. No model is called."
)

render_chat(selected_case)

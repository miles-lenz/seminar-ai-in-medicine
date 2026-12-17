import httpx
import streamlit as st
from openai import APIError

from src.pipeline import REF_MODEL, run_cdss
from src.uq import get_uncertainty_level

STATUS_PRESENTATION = {
    "low": ("Low estimated uncertainty", "green"),
    "moderate": ("Moderate estimated uncertainty", "yellow"),
    "high": ("High estimated uncertainty", "red"),
}

if "messages" not in st.session_state:
    st.session_state["messages"] = []


def render_uncertainty_metrics(result):
    total, aleatoric, epistemic = st.columns(3)
    total.markdown(
        f"**Total uncertainty:** {result['tu']:.3f}",
        help="A single overall estimate from the uncertainty calculation.",
    )
    aleatoric.markdown(
        f"**Aleatoric uncertainty:** {result['au']:.3f}",
        help="Uncertainty caused by ambiguity or noise in the input or data.",
    )
    epistemic.markdown(
        f"**Epistemic uncertainty:** {result['eu']:.3f}",
        help="Uncertainty from limited model knowledge, often reflected in model disagreement.",
    )


def render_assessment_details(result):
    st.caption(
        "Model outputs used to calculate uncertainty; not independently verified."
    )
    st.write(
        "Uncertainty is estimated from sentence embeddings of the sampled model "
        "responses and their pairwise cosine similarities."
    )

    st.markdown(f"**Reference model: `{REF_MODEL}`**")
    for index, response in enumerate(result["ref_responses"], start=1):
        st.markdown(f"Sample {index}")
        st.write(response)

    st.markdown("**Auxiliary models**")
    for model, responses in result["aux_responses"].items():
        st.markdown(f"`{model}`")
        for index, response in enumerate(responses, start=1):
            st.markdown(f"Sample {index}")
            st.write(response)


def render_answer_card(result, card_id):
    level = result["uncertainty_level"]
    badge_label, badge_color = STATUS_PRESENTATION[level]
    answer_acknowledged = st.session_state.get(f"ack_{card_id}", False)

    with st.container(border=True):
        st.badge(badge_label, color=badge_color)
        render_uncertainty_metrics(result)

        if level == "low":
            st.caption("RESPONSE")
            st.write(result["answer"])
        elif level == "moderate" and not answer_acknowledged:
            st.write(
                "This answer may be incomplete or incorrect. For medical decisions, "
                "confirm with a clinician before relying on it."
            )
            if st.button(
                "Acknowledge uncertainty and show answer",
                key=f"ack_{card_id}",
            ):
                st.session_state[f"ack_{card_id}"] = True
                st.rerun()
        elif level == "moderate":
            st.caption("RESPONSE (uncertainty acknowledged)")
            st.write(result["answer"])
        else:
            st.markdown("**Answer withheld**")
            st.write(
                "The model responses were too uncertain to provide an answer. "
                "Please consult a medical professional for guidance."
            )

    with st.expander("How was this assessed?"):
        render_assessment_details(result)


def render_message(message, index):
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["content"])
    elif message["kind"] == "error":
        with st.chat_message("assistant"):
            st.error(message["content"])
    elif not message["result"]["is_medical"]:
        with st.chat_message("assistant"):
            st.write(
                "I can only help with medical questions. This appears to be outside of scope."
            )
    else:
        render_answer_card(message["result"], f"message_{index}")


st.title("Medical Q&A")
st.caption("Ask a question to get a model response and uncertainty estimates.")

messages = st.session_state["messages"]
if not messages:
    st.info("Enter a question below to run the model ensemble.")
else:
    for index, message in enumerate(messages):
        render_message(message, index)

if prompt := st.chat_input("Ask a medical question..."):
    st.session_state["messages"].append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        with st.chat_message("assistant"), st.spinner(
            "Running the model ensemble and estimating uncertainty. "
            "This may take 1-2 minutes."
        ):
            result = run_cdss(prompt)
            if result["is_medical"]:
                result["uncertainty_level"] = get_uncertainty_level(result["tu"])
    except (APIError, httpx.HTTPError, OSError, RuntimeError, ValueError) as error:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "kind": "error",
                "content": f"Could not complete the analysis: {error}",
            }
        )
    else:
        st.session_state["messages"].append(
            {"role": "assistant", "kind": "result", "result": result}
        )

    st.rerun()

"""
pages/6_AI_Assistant.py

Conversational chart-request interface. Prompts like "Show sales by
city" are parsed by the rule-based utils/ai.py layer into a structured
chart request, rendered immediately, with the equivalent code shown for
transparency and reuse. No paid API is used -- see utils/ai.py to later
wire in Gemini or OpenAI behind the same three functions.
"""

import streamlit as st

from utils.ai import generate_code, parse_prompt, recommend_chart
from utils.style import inject_custom_css
from utils.visualization import ChartValidationError, create_chart

st.set_page_config(page_title="AI Assistant", layout="wide")
inject_custom_css()

st.title("AI Assistant")
st.caption(
    "Describe the chart you want in plain English, e.g. \"Show sales by city\" "
    "or \"Compare profit by region\"."
)

if st.session_state.get("df") is None:
    st.warning("Upload a dataset first.")
    st.stop()

df = st.session_state.df

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message.get("figure") is not None:
            st.plotly_chart(message["figure"], use_container_width=True)

        if message.get("code"):
            st.code(message["code"], language="python")

prompt = st.chat_input("Ask for a chart...")

if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    parsed = parse_prompt(prompt, df)

    if not parsed["chart_type"]:
        parsed["chart_type"] = recommend_chart(df, parsed)

    with st.chat_message("assistant"):
        if parsed["x"] is None:
            response_text = (
                "I couldn't confidently match any column names in your dataset to that "
                "request. Try mentioning a column name directly, e.g. \"bar chart of "
                f"{df.columns[0]}\"."
            )
            st.write(response_text)
            st.session_state.chat_history.append({"role": "assistant", "content": response_text})
        else:
            try:
                fig = create_chart(
                    df,
                    chart_type=parsed["chart_type"],
                    x=parsed["x"],
                    y=parsed["y"],
                    color=parsed["color"],
                    aggregation=parsed["aggregation"],
                    theme="plotly_white",
                )
                code_snippet = generate_code(parsed)

                response_text = (
                    f"Here's a **{parsed['chart_type']}** chart of "
                    f"{parsed['y'] + ' by ' if parsed['y'] else ''}{parsed['x']}"
                    f"{', colored by ' + parsed['color'] if parsed['color'] else ''}."
                )

                st.write(response_text)
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Show generated code"):
                    st.code(code_snippet, language="python")

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response_text,
                    "figure": fig,
                    "code": code_snippet,
                })

            except ChartValidationError as exc:
                st.error(str(exc))
                st.session_state.chat_history.append({"role": "assistant", "content": str(exc)})

st.divider()

with st.expander("Example prompts"):
    st.markdown(
        """
        - "Show sales by city"
        - "Compare profit by region"
        - "Create a scatter plot of age vs salary"
        - "Distribution of order value"
        - "Correlation heatmap"
        """
    )

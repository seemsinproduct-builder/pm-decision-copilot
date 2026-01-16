import gradio as gr
import pandas as pd
import openai
import os

# Set OpenAI API key
openai.api_key = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """
You are a senior B2B Product Leader.
Your job is to help Product Managers make better decisions.

Given business data and a PM question:
1. Summarize what is happening
2. Highlight key insights
3. Present 2–3 decision options
4. Explain risks and assumptions
5. Recommend the best next action

Use simple business language.
Avoid technical jargon.
"""

def decision_copilot(file, question):
    df = pd.read_csv(file)
    data_summary = df.describe(include="all").to_string()

    user_prompt = f"""
Here is a summary of the data:
{data_summary}

PM Question:
{question}
"""

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.3
    )

    return response["choices"][0]["message"]["content"]

app = gr.Interface(
    fn=decision_copilot,
    inputs=[
        gr.File(label="Upload CSV (metrics, churn, funnel data)"),
        gr.Textbox(label="What decision are you trying to make?", lines=3)
    ],
    outputs=gr.Textbox(label="AI Decision Insight", lines=15),
    title="PM Decision Copilot",
    description="AI-powered decision assistant for Product Managers"
)

if __name__ == "__main__":
    app.launch()

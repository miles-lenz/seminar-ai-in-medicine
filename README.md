# AI in Medicine - Uncertainty-Aware Medical Q&A

This project is a local medical question-answering demo built with Streamlit and Ollama. It sends a question to an ensemble of language models, estimates uncertainty from the similarity of their responses, and adjusts or withholds the answer depending on the estimated confidence.

## Features

- Streamlit chat interface for medical questions
- Medical/non-medical prompt filtering
- Multiple local model responses
- Total, aleatoric, and epistemic uncertainty estimates
- Low-uncertainty answers shown directly, moderate-uncertainty answers requiring acknowledgment, and high-uncertainty answers withheld

## Requirements

- Python 3.13 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally on port `11434`
- The following Ollama models:
  - `llama3.1:8b`
  - `qwen2.5:7b`
  - `mistral:7b`
  - `tev1:0.8b`

## Installation

Clone the repository and install the Python dependencies:

```powershell
git clone https://github.com/miles-lenz/seminar-ai-in-medicine.git
cd seminar-ai-in-medicine
uv sync
```

Install or update the required Ollama models:

```powershell
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
ollama pull mistral:7b
ollama pull tev1:0.8b
```

Start Ollama, then start the app:

```powershell
uv run streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## How It Works

1. A small classifier checks whether the prompt is medical.
2. The reference model and two auxiliary models generate responses.
3. Response embeddings are compared using cosine similarity.
4. The app reports:
   - **Aleatoric uncertainty:** variation within the reference-model responses
   - **Epistemic uncertainty:** disagreement across models
   - **Total uncertainty:** combined estimate

The uncertainty thresholds are currently `0.25` for low uncertainty and `0.55` for high uncertainty.

## Safety Notice

This is an experimental demonstration, not a medical device or a substitute for professional medical advice. Model outputs may be incomplete or incorrect and should not be used for diagnosis or treatment decisions.

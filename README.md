# Intermediate Chatbot (LangGraph)

A Python chatbot workflow built with LangGraph + LangChain.

It supports two model providers:
- **Ollama** (default)
- **Google Gemini**

The script builds a ReAct-style tool-calling graph and exports a workflow image as `graph.png`.

---

## What this project does

- Creates a stateful assistant graph using `StateGraph`
- Lets the model call tools when needed
- Includes these tools:
	- `search_duckduckgo(query)`
	- `add(a, b)`
	- `multiply(a, b)`
- Compiles the graph and renders a Mermaid PNG diagram
- Saves the diagram to `graph.png`

---

## Project structure

```
.
├── main.py
├── requirements.txt
└── README.md
```

---

## Prerequisites

- Python 3.10+
- `pip`
- (Optional) Ollama installed locally if using `MODEL_PROVIDER=ollama`
- (Optional) Google API key if using `MODEL_PROVIDER=google`

---

## Step-by-step setup

### 1) Clone and enter the project

```bash
git clone https://github.com/Orney2009/intermediate-chatbot.git
cd intermediate-chatbot
```

### 2) Create and activate a virtual environment

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Configure environment variables

Create a `.env` file in the project root.

#### Option A — Ollama (default)

```env
MODEL_PROVIDER=ollama
MODEL_NAME=llama3:8b
# Optional:
# OLLAMA_BASE_URL=http://localhost:11434
```

If needed, pull the model:
```bash
ollama pull llama3:8b
```

#### Option B — Google Gemini

```env
MODEL_PROVIDER=google
MODEL_NAME=gemini-1.5-flash
GOOGLE_API_KEY=your_google_api_key_here
```

---

## Run the project

```bash
python3 main.py
```

Expected result:
- A file named `graph.png` is created in the root folder
- In IPython/Jupyter environments, the graph image is also displayed inline

---

## Environment variables reference

- `MODEL_PROVIDER`
	- Allowed: `ollama`, `google`
	- Default: `ollama`
- `MODEL_NAME`
	- Optional override for provider model
	- Default:
		- `llama3:8b` for Ollama
		- `gemini-1.5-flash` for Google
- `GOOGLE_API_KEY`
	- Required when `MODEL_PROVIDER=google`
- `OLLAMA_BASE_URL`
	- Optional custom Ollama endpoint

---

## How the script is organized

`main.py` is structured in clear sections:

1. **Configuration** (`load_dotenv`)
2. **State schema** (`State` with message accumulation)
3. **Tool definitions** (`search_duckduckgo`, `add`, `multiply`)
4. **LLM builder** (`build_llm` for provider selection)
5. **Graph builder** (`build_graph` with assistant + tools nodes)
6. **Runtime entry point** (`main` to build graph and export PNG)

---

## Troubleshooting

### `Import "IPython.display" could not be resolved from source`

Install dependencies in the active interpreter:

```bash
pip install -r requirements.txt
```

Then ensure VS Code is using the same interpreter (`Python: Select Interpreter`).

### `GOOGLE_API_KEY is required when MODEL_PROVIDER=google`

Add `GOOGLE_API_KEY` to your `.env` file.

### Ollama connection errors

- Verify Ollama is installed and running
- Check model availability: `ollama list`
- If using custom host/port, set `OLLAMA_BASE_URL`

---

## Notes

- The script currently focuses on graph creation/visualization.
- The generated `graph.png` is a structural workflow diagram of the agent pipeline.

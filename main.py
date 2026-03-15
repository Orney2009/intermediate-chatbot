"""Intermediate chatbot with LangGraph tool-calling flow.

This script supports two model providers:
- Ollama (default)
- Google Gemini

It builds a ReAct-style graph where the assistant can call tools,
executes the graph wiring, and exports a PNG diagram of the workflow.
"""

# --- Standard library ---
import os
from typing import Annotated

# --- Third-party: LangChain / LangGraph ---
from langchain_community.chat_models import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

# --- Third-party: Utilities ---
from dotenv import load_dotenv

try:
    from IPython.display import Image, display
except ImportError:
    Image = None
    display = None


# --- 1) Configuration ---
# Load environment variables from .env (if present).
load_dotenv()


# --- 2) State schema ---
class State(TypedDict):
    # add_messages merges new messages into history instead of overwriting it.
    messages: Annotated[list, add_messages]


# --- 3) Tool definitions ---
def search_duckduckgo(query: str) -> str:
    """Search DuckDuckGo for web results related to the query."""
    search = DuckDuckGoSearchRun()
    return search.invoke(query)


def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


# --- 4) LLM builder ---
def build_llm():
    """Build and return the chat model based on environment configuration.

    Environment variables:
    - MODEL_PROVIDER: 'ollama' (default) or 'google'
    - MODEL_NAME: overrides default provider model
    - GOOGLE_API_KEY: required when MODEL_PROVIDER=google
    - OLLAMA_BASE_URL: optional custom Ollama endpoint
    """
    provider = os.getenv("MODEL_PROVIDER", "ollama").lower()
    model_name = os.getenv(
        "MODEL_NAME",
        "gemini-1.5-flash" if provider == "google" else "llama3:8b",
    )

    if provider == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is required when MODEL_PROVIDER=google."
            )
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise ImportError(
                "Missing dependency 'langchain-google-genai'. "
                "Install with: pip install langchain-google-genai"
            ) from exc
        return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)

    if provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL")
        if base_url:
            return ChatOllama(model=model_name, base_url=base_url)
        return ChatOllama(model=model_name)

    raise ValueError("MODEL_PROVIDER must be 'ollama' or 'google'.")


# --- 5) Graph builder ---
def build_graph(llm):
    """Create and compile the LangGraph agent workflow."""
    tools = [search_duckduckgo, add, multiply]
    llm_with_tools = llm.bind_tools(tools)

    def chatbot(state: State):
        # Step A: Let the assistant decide to answer directly or call a tool.
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    # Step B: Create graph and register nodes.
    graph_builder = StateGraph(State)
    graph_builder.add_node("assistant", chatbot)
    graph_builder.add_node("tools", ToolNode(tools))

    # Step C: Wire execution edges.
    graph_builder.add_edge(START, "assistant")
    graph_builder.add_conditional_edges("assistant", tools_condition)
    graph_builder.add_edge("tools", "assistant")

    # Step D: Compile graph into runnable object.
    return graph_builder.compile()


# --- 6) Runtime entry point ---
def main() -> None:
    """Build model + graph and export a PNG visualization."""
    # Step 1: Build the selected LLM provider.
    llm = build_llm()

    # Step 2: Build and compile the graph.
    react_graph = build_graph(llm)

    # Step 3: Generate the diagram bytes once and reuse.
    graph_png = react_graph.get_graph().draw_mermaid_png()

    # Step 4: Display image inline when running in IPython/Jupyter.
    if Image is not None and display is not None:
        display(Image(graph_png))

    # Step 5: Always save diagram to a local file.
    with open("graph.png", "wb") as file:
        file.write(graph_png)


if __name__ == "__main__":
    main()

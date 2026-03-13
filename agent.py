from typing import Annotated
from typing_extensions import TypedDict

from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import get_search_tool

# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# ── Build graph ────────────────────────────────────────────────────────────────

def build_agent():
    search_tool = get_search_tool(max_results=3)
    tools = [search_tool]

    llm = ChatCohere(model="command-r-plus-08-2024", temperature=0.5)
    llm_with_tools = llm.bind_tools(tools)

    system_prompt = SystemMessage(content="""You are a research agent. 
    Your job is to answer complex, multi-hop questions accurately.
    Use the search tool as many times as needed to gather evidence before answering.
    Critically evaluate search results and combine information to form a final answer.
    Never rely on just one source — cross-check information across multiple search results.
    Only answer once you have enough information and you have validated it from multiple sources — do not guess.""")

    def call_model(state: AgentState):
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState):
        last = state["messages"][-1]
        if last.tool_calls:
            return "tools"
        return END

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")

    return graph.compile()

# ── Public interface ───────────────────────────────────────────────────────────

_agent = None

def run_agent(question: str) -> dict:
    global _agent
    if _agent is None:
        _agent = build_agent()

    result = _agent.invoke({
        "messages": [HumanMessage(content=question)]
    })

    messages = result["messages"]
    raw = messages[-1].content
    if isinstance(raw, list):
        answer = " ".join(block["text"] for block in raw if block.get("type") == "text")
    else:
        answer = raw

    # Count how many tool calls were made (= search steps)
    steps = sum(1 for m in messages if hasattr(m, "tool_calls") and m.tool_calls)

    return {"answer": answer, "steps": steps}
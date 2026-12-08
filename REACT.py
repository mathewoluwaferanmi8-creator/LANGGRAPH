from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
import os


load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

@tool
def add(a:int, b:int):
    """this is a simple tool that adds two numbers together"""
    return a + b

@tool
def subtract(a:int, b:int):
    """subtraction function"""
    return a - b
@tool
def multiply(a:int, b:int):
    """multiplication function"""
    return a * b


tools =[add, subtract, multiply]

api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL")
llm = ChatOpenAI(
    model=model,
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
).bind_tools(tools)

def process(state:AgentState) -> AgentState:
    system_message = SystemMessage(content="You are a helpful assistant, please answer the users questions to the best of your ability.")
    response = llm.invoke([system_message] + state["messages"])
    return{"messages": [response]}

def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return"continue"

graph = StateGraph(AgentState)
graph.add_node("our_agent", process)
tool_node = ToolNode(tools=tools)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("our_agent")
graph.add_conditional_edges("our_agent", should_continue, {"continue": "tool_node", "end": END})
graph.add_edge("tool_node", "our_agent")
app = graph.compile()

def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

inputs = {"messages": [("user", "Add 40 + 12 and then multiply the result by 6, Also tell me a joke please.")]}
print_stream(app.stream(inputs, stream_mode="values"))

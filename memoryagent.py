from typing import TypedDict, List, Union
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]


api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL")

llm = ChatOpenAI(model=model, api_key=api_key, base_url="https://openrouter.ai/api/v1")

def process(state:AgentState) -> AgentState:
    response = llm.invoke(state["messages"])
    state["messages"].append(AIMessage(content=response.content))
    print(f"\nAI: {response.content}\n")
    return state

graph = StateGraph(AgentState)
graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

workflow = graph.compile()

conversation_history = []

question = input("please enter your question for the AI: ")

while question.lower() != "exit":
    user_message = HumanMessage(content=question)
    conversation_history.append(user_message)
    result = workflow.invoke({"messages": conversation_history})
    conversation_history = result["messages"]
    question = input("please enter your question for the AI: ")

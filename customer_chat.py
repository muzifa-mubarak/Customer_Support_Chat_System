from typing import TypedDict, Literal, List
from langgraph.types import Command
from langgraph.graph import MessagesState, StateGraph, START
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from langchain.agents import create_agent

from tools import (
    get_customer_data,
    calculate_retention_offer,
    update_customer_status,
    technical_rag,
)

from llm import llm

class State(MessagesState):
    next: str



def make_supervisor_node(llm: BaseChatModel, members: List[str]):

    options = ["FINISH"] + members

    class Router(TypedDict):
        next: Literal[*options]

    def supervisor(state: State) -> Command[Literal[*members, "__end__"]]:

        # Different routing logic depending on hierarchy level
        if "technical team" in members:
            system_prompt = (
                "You are the top-level supervisor managing: "
                f"{members}. "
                "If the user asks about technical issues, API usage, "
                "errors, product features, integrations, or documentation "
                "route to technical team. "
                "If the user asks about billing, cancellation, retention, "
                "or account-related issues route to problem solver team. "
                "When complete respond with FINISH."
            )
        else:
            system_prompt = (
                "You manage retention workflow. "
                f"Available workers: {members}. "
                "Use data node to fetch customer data. "
                "Use problem solver node to generate retention offers. "
                "If customer insists on cancellation after retention attempts, "
                "route to processor team. "
                "When complete respond with FINISH."
            )

        messages = [{"role": "system", "content": system_prompt}] + state["messages"]

        response = llm.with_structured_output(Router).invoke(messages)
        goto = response["next"]

        if goto == "FINISH":
            goto = "__end__"

        return Command(goto=goto, update={"next": goto})

    return supervisor


data_agent = create_react_agent(
    llm,
    tools=[get_customer_data]
)

def data_node(state: State) -> Command[Literal["supervisor"]]:
    result = data_agent.invoke(state)
    return Command(
        update={
            "messages": [
                HumanMessage(
                    content=result["messages"][-1].content,
                    name="data node"
                )
            ]
        },
        goto="supervisor"
    )


problem_solver_agent = create_agent(
    llm,
    tools=[calculate_retention_offer]
)

def problem_solver_node(state: State) -> Command[Literal["supervisor"]]:
    result = problem_solver_agent.invoke(state)
    return Command(
        update={
            "messages": [
                HumanMessage(
                    content=result["messages"][-1].content,
                    name="problem solver node"
                )
            ]
        },
        goto="supervisor"
    )


processor_agent = create_react_agent(
    llm,
    tools=[get_customer_data, update_customer_status]
)

def processor_node(state: State) -> Command[Literal["supervisor"]]:
    result = processor_agent.invoke(state)
    return Command(
        update={
            "messages": [
                HumanMessage(
                    content=result["messages"][-1].content,
                    name="processor team"
                )
            ]
        },
        goto="supervisor"
    )

problem_solving_supervisor_node = make_supervisor_node(
    llm,
    ["data node", "problem solver node", "processor team"]
)

problem_solver = StateGraph(State)

problem_solver.add_node("data node", data_node)
problem_solver.add_node("problem solver node", problem_solver_node)
problem_solver.add_node("processor team", processor_node)
problem_solver.add_node("supervisor", problem_solving_supervisor_node)

problem_solver.add_edge(START, "supervisor")

problem_solver_graph = problem_solver.compile()



technical_agent = create_react_agent(
    llm,
    tools=[technical_rag]
)

def technical_node(state: State) -> Command[Literal["supervisor"]]:
    result = technical_agent.invoke(state)
    return Command(
        update={
            "messages": [
                HumanMessage(
                    content=result["messages"][-1].content,
                    name="technical team"
                )
            ]
        },
        goto="supervisor"
    )



team_supervisor_node = make_supervisor_node(
    llm,
    ["problem solver team", "technical team"]
)

def call_problem_solver_team(state: State) -> Command[Literal["supervisor"]]:
    response = problem_solver_graph.invoke(state)
    return Command(
        update={
            "messages": [
                HumanMessage(
                    content=response["messages"][-1].content,
                    name="problem solver team"
                )
            ]
        },
        goto="supervisor"
    )


super_Builder = StateGraph(State)

super_Builder.add_node("problem solver team", call_problem_solver_team)
super_Builder.add_node("technical team", technical_node)
super_Builder.add_node("supervisor", team_supervisor_node)

super_Builder.add_edge(START, "supervisor")

super_Builder_graph = super_Builder.compile()



user_input = input("Enter user message: ")

for s in super_Builder_graph.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": user_input
            }
        ]
    },
    {"recursion_limit": 30}
):
    print(s)
    print("----")
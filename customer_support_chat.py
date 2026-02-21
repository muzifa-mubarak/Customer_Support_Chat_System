from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
import pandas as pd
import json
import re
from typing import TypedDict, Literal, List
from langgraph.types import Command
from langchain_core.messages import BaseMessage
from langgraph.graph import MessagesState
from langchain_core.language_models import BaseChatModel
from langgraph.graph import StateGraph,START
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from tools import get_customer_data, calculate_retention_offer, update_customer_status
from llm import llm


class State(MessagesState):
  next:str

def make_supervisor_node(llm:BaseChatModel,members:List[str])->str:
  options=["FINISH"]+members
  system_prompt=(
      "you are the supervisor tasked with managing a conversation between us"
      f'following workers: {members}.Given the following user request,'
      "respond with a worker to act next.Each worker will perform a"
      "task and respond with their result and status.When finished,"
      "respond with FINISH")

  class Router(TypedDict):
    next:Literal[*options]

  def supervisor(state:State) -> Command[Literal[*members, "__end__"]]:
      messages = [
          {"role": "system", "content": system_prompt}
      ] + state["messages"]

      response = llm.with_structured_output(Router).invoke(messages)
      goto = response["next"]

      if goto == "FINISH":
          goto = "__end__"

      return Command(goto=goto, update={"next": goto})
  return supervisor

data_agent=create_react_agent(
    llm,
    tools=[get_customer_data])

def data_node(state: State) -> Command[Literal["supervisor"]]:
  result=data_agent.invoke(state)
  return Command(
      update={"messages":[HumanMessage(content=result["messages"][-1].content,name="data node")]
              },
      goto="supervisor"
  )

problem_solver_agent=create_agent(
    llm,
    tools=[calculate_retention_offer])

def problem_solver_node(state: State) -> Command[Literal["supervisor"]]:
  result=problem_solver_agent.invoke(state)
  return Command(
      update={"messages":[HumanMessage(content=result["messages"][-1].content,name="problem solver node")]
              },
      goto="supervisor"
  )
  
problem_solving_supervisor_node=make_supervisor_node(llm,["data node","problem solver node"])

problem_solver=StateGraph(State)
problem_solver.add_node("data node",data_node)
problem_solver.add_node("problem solver node",problem_solver_node)
problem_solver.add_node("supervisor",problem_solving_supervisor_node)
problem_solver.add_edge(START,"supervisor")
problem_solver_graph=problem_solver.compile()

processor_agent=create_react_agent(
    llm,tools=[get_customer_data,update_customer_status]
)

def processor_node(state: State) -> Command[Literal["supervisor"]]:
  result=processor_agent.invoke(state)
  return Command(
      update={"messages":[HumanMessage(content=result["messages"][-1].content,name="processor node")]
              },
      goto="supervisor"
  )

processor_supervisor_node=make_supervisor_node(llm,["processor node"])

processor=StateGraph(State)
processor.add_node("processor node",processor_node)
processor.add_node("supervisor",processor_supervisor_node)
processor.add_edge(START,"supervisor")
processor_graph=processor.compile()


team_supervisor_node=make_supervisor_node(llm,["problem solver team","processor team"])

def call_problem_solver_team(state:State)->Command[Literal["supervisor"]]:
  response=problem_solver_graph.invoke(state)
  return Command(
      update={"messages":[HumanMessage(content=response["messages"][-1].content,name="problem solver team")]
              },
      goto="supervisor"
  )

def call_processor_team(state:State)->Command[Literal["supervisor"]]:
  response=processor_graph.invoke(state)
  return Command(
      update={"messages":[HumanMessage(content=response["messages"][-1].content,name="processor team")]
              },
      goto="supervisor"
  )

super_Builder=StateGraph(State)
super_Builder.add_node("problem solver team",call_problem_solver_team)
super_Builder.add_node("processor team",call_processor_team)
super_Builder.add_node("supervisor",team_supervisor_node)
super_Builder.add_edge(START,"supervisor")
super_Builder_graph=super_Builder.compile()


user_input=input("Enter user message: ")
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










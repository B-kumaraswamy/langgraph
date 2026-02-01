from typing import Annotated
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool 
from langchain_core.messages import BaseMessage
import os
from dotenv import load_dotenv 
load_dotenv()

os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')
os.environ['GROQ_API_KEY'] = os.getenv('GROQ_API_KEY')
os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')

print(f"OpenAI Key exists: {bool(os.getenv('OPENAI_API_KEY'))}")
print(f"Groq Key exists: {bool(os.getenv('GROQ_API_KEY'))}")
class State(BaseModel):
    messages : Annotated[list[BaseMessage], add_messages]


model = ChatOpenAI(temperature = 0)

# def make_default_graph():
#     graph_work_flow = StateGraph(State)

#     def call_mode(state : State):
#         return {'messages' : [model.invoke(state.messages)]}

#     graph_work_flow.add_node('agent', call_mode)

#     graph_work_flow.add_edge(START, 'agent')
#     graph_work_flow.add_edge('agent', END)

#     agent = graph_work_flow.compile()

#     return agent

# agent = make_default_graph()

def make_alternate_graph():
    '''
    make a tool calling agent
    '''

    @tool 
    def add(a:int, b:int) -> int:
        """Add two numbers together."""
        return a + b

    tool_node = ToolNode([add])
    model_with_tools = model.bind_tools([add])

    def call_mode(state : State):
        return {'messages' : [model_with_tools.invoke(state.messages)]}

    # def should_continue(state:State):
    #     if state.messages[-1].tool_calls:
    #         return 'tools'
    #     else:
    #         return '__end__'

    graph_flow = StateGraph(State)
    graph_flow.add_node('agent', call_mode)
    graph_flow.add_edge(START, 'agent')
    graph_flow.add_node('tools', tool_node)

    graph_flow.add_edge('tools', 'agent')
    
    graph_flow.add_conditional_edges('agent', tools_condition)

    agent = graph_flow.compile()

    return agent

agent = make_alternate_graph()

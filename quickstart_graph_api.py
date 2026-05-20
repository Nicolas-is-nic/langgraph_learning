# 步骤 1: 定义工具和模型
import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.chat_models import init_chat_model

# 加载 .env 文件
load_dotenv(override=True)

# model_name = "XIAOMI"
model_name = "QWEN"

model = init_chat_model(
    model=os.getenv(f"{model_name}_MODEL"),
    model_provider="openai",
    api_key=os.getenv(f"{model_name}_API_KEY"),
    base_url=os.getenv(f"{model_name}_BASE_URL"),
    extra_body={"enable_thinking": False}
)


# 定义工具
@tool
def multiply(a: int, b: int) -> int:
    """将 `a` 和 `b` 相乘。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b


@tool
def add(a: int, b: int) -> int:
    """将 `a` 和 `b` 相加。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a + b


@tool
def divide(a: int, b: int) -> float:
    """将 `a` 除以 `b`。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a / b


# 将工具绑定到模型
# bind_tools 的作用：告诉 LLM "你可以使用这些工具"。LLM 在回复时不会直接执行工具，
# 而是在 AIMessage 中生成一个 tool_calls 字段（包含工具名和参数），
# 由我们的 tool_node 节点来实际执行。
tools = [add, multiply, divide]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = model.bind_tools(tools)

# 步骤 2: 定义状态

from langchain.messages import AnyMessage
from typing_extensions import TypedDict, Annotated
import operator

# State 是整个图的"全局内存"，所有节点共享这份状态。
#
# TypedDict 的作用：定义一个字典的类型结构。这里声明 State 必须包含 messages 和 llm_calls 两个 key。
# 它不会创建实际的字典实例，只是一种类型约束，告诉 LangGraph "状态里有哪些字段、每个字段是什么类型"。
#
# Annotated[list[AnyMessage], operator.add] 的含义：
# - list[AnyMessage]：这个字段的值是一个消息列表（HumanMessage、AIMessage、ToolMessage 等）
# - operator.add：这是 Reducer 函数。当节点返回 {"messages": [新消息]} 时，
#   LangGraph 不是覆盖旧的消息列表，而是用 operator.add 把新消息追加到旧列表末尾。
#   这样每个节点都能看到完整的对话历史。
#
# 如果不指定 Reducer（比如 llm_calls 字段），则节点返回的值会直接覆盖旧值。
class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    llm_calls: int

# 步骤 3: 定义模型节点
from langchain.messages import SystemMessage


def llm_call(state: dict):
    """LLM 决定是否需要调用工具"""
    # 节点函数的返回值会被 LangGraph 合并进全局 State。
    # 返回的字典 key 必须是 State 里已声明的字段名，否则 LangGraph 不认识。
    #
    # 为什么 messages 的 value 要包成列表 [AIMessage(...)]？
    # 因为 messages 字段定义的是 list 类型，Reducer operator.add 的合并逻辑是
    # "把新列表追加到旧列表末尾"。所以必须返回列表，即使里面只有一个元素。
    #
    # llm.invoke() 的输入是完整对话历史（state["messages"]），
    # 这样模型才能看到上下文，生成有连贯性的回复。如果只传最新一条（state["messages"][-1]），
    # 模型就失去历史记忆了。
    #
    # llm.invoke() 的输出是一个 AIMessage 对象。如果模型决定调用工具，
    # AIMessage 中会包含 tool_calls 字段（一个列表），例如：
    #   AIMessage(content="", tool_calls=[{"name": "add", "args": {"a": 3, "b": 4}, "id": "call_xxx"}])
    # 如果模型不需要调用工具，则只有 content 字段，tool_calls 为空。

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content="你是一个有用的助手，负责对一组输入执行算术运算。"
                    )
                ]
                + state["messages"]
            )
        ],
        "llm_calls": state.get('llm_calls', 0) + 1
    }


# 步骤 4: 定义工具节点

from langchain.messages import ToolMessage


def tool_node(state: dict):
    """执行工具调用"""
    # state["messages"][-1] 取最后一条消息，即 LLM 刚生成的 AIMessage。
    # AIMessage.tool_calls 是一个列表，每个元素是一个字典，结构如下：
    #   {"name": "add", "args": {"a": 3, "b": 4}, "id": "call_xxx"}
    # - name: 要调用的工具名称
    # - args: 工具的参数
    # - id: 这次工具调用的唯一标识，用于将 ToolMessage 和 AIMessage 关联起来
    #
    # ToolMessage 是工具执行结果的包装，必须传 tool_call_id，
    # 这样 LangGraph 才知道这条结果对应的是哪次工具调用。
    # 它的 content 就是工具函数的返回值（这里直接是数值）。

    result = []
    for tool_call in state["messages"][-1].tool_calls:
        tool = tools_by_name[tool_call["name"]]
        observation = tool.invoke(tool_call["args"])
        result.append(ToolMessage(content=observation, tool_call_id=tool_call["id"]))
    return {"messages": result}

# 步骤 5: 定义结束判断逻辑

from typing import Literal
from langgraph.graph import StateGraph, START, END

# START 的定义是：START = sys.intern("__start__")
# sys.intern() 的作用：把一个字符串放进全局字符串池，之后所有相同内容的字符串都复用同一个对象。
# 它本质上就是一个被 intern 优化过的普通字符串，代表图的入口点。
#
# END 代表图的终止点。

# 条件边函数：根据 LLM 是否进行了工具调用，决定路由到工具节点还是结束
#
# 边（Edges）将控制流从一个节点路由到下一个节点。
# 条件边（Conditional edges）从单个节点开始，通常包含 if 语句，
# 根据当前图状态路由到不同的节点。这些函数接收当前的图 state 并返回一个字符串
# （或字符串列表），指示接下来要调用哪个（或哪些）节点。
#
# 这里通过调用 add_conditional_edges 将此函数提供给图，
# 这会告诉图：无论何时 llm_call 节点完成，都要检查此函数以确定下一步去哪里。
#
# 如果存在工具调用，路由到 tool_node；如果不存在，路由到 END。
def should_continue(state: MessagesState) -> Literal["tool_node", END]:
    """根据 LLM 是否发起了工具调用来决定是继续循环还是停止"""

    messages = state["messages"]
    last_message = messages[-1]

    # 如果 LLM 发起了工具调用，则执行工具
    if last_message.tool_calls:
        return "tool_node"

    # 否则停止（回复用户）
    return END

# 步骤 6: 构建智能体

# 图可以处理两个关键任务：
# 一、每个节点可以接收当前状态作为输入，并输出状态的更新
# 二、对消息的更新将追加到现有列表而不是覆盖（由 Annotated + Reducer 保证）

# 构建工作流
agent_builder = StateGraph(MessagesState)

# 添加节点
# 第一个参数是节点名称（唯一标识），第二个参数是该节点被调用时执行的函数
agent_builder.add_node("llm_call", llm_call)
agent_builder.add_node("tool_node", tool_node)

# 添加边以连接节点
# add_edge(START, "llm_call")：从入口点直接进入 llm_call 节点
# 只要用 add_edge 把 START 和某个节点连起来，LangGraph 就知道那是入口节点。
# 调用 graph.invoke() 或 graph.stream() 时，数据会先经过 START，START 把数据原样传给下一个节点。
agent_builder.add_edge(START, "llm_call")
agent_builder.add_conditional_edges(
    "llm_call",
    should_continue,
    ["tool_node", END]
)
# add_edge("tool_node", "llm_call")：工具执行完毕后，回到 llm_call 节点，
# 让 LLM 看到工具结果后再决定下一步（继续调用工具还是回复用户）
agent_builder.add_edge("tool_node", "llm_call")

# 编译智能体
# compile() 会创建一个 CompiledGraph，它检查图的完整性（比如有没有孤立节点），
# 然后返回一个可调用的图对象。必须编译后才能 invoke/stream。
agent = agent_builder.compile()

from IPython.display import Image, display
# 显示智能体图
display(Image(agent.get_graph(xray=True).draw_mermaid_png()))

# 调用
#
# invoke vs stream 的区别：
# - invoke：同步调用，等整个图跑完，一次性返回最终 State（一个 dict）
# - stream：流式调用，图每执行完一个节点，就立刻返回一个中间结果（每次产出一个 dict）
#
# stream 的 event 结构是 {节点名: State}：
#   event 1: {"llm_call": {"messages": [..., AIMessage(tool_calls=[...])]}}
#   event 2: {"tool_node": {"messages": [..., ToolMessage("7")]}}
#   event 3: {"llm_call": {"messages": [..., AIMessage("3加4的结果是7")]}}
# 用 event.values() 可以不关心节点名字直接拿 State。
#
# 这里用 invoke 是因为示例简单，不需要流式输出。实际对话场景推荐用 stream，用户体感更快。
from langchain.messages import HumanMessage
messages = [HumanMessage(content="计算 3 加 4。")]
messages = agent.invoke({"messages": messages})
for m in messages["messages"]:
    m.pretty_print()

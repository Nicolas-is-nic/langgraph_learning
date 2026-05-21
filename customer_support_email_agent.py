#!/usr/bin/env python
# coding: utf-8

import os
import io

from typing import TypedDict, Literal
from dotenv import load_dotenv
from PIL import Image as PILImage
from langchain.messages import HumanMessage
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command, RetryPolicy
from langgraph.checkpoint.memory import MemorySaver

# 加载 .env 文件
load_dotenv(override=True)

model_name = "XIAOMI"
# model_name = "QWEN"

llm = init_chat_model(
    model=os.getenv(f"{model_name}_MODEL"),
    model_provider="openai",
    api_key=os.getenv(f"{model_name}_API_KEY"),
    base_url=os.getenv(f"{model_name}_BASE_URL"),
    extra_body={"enable_thinking": False}
)


# 定义邮件分类结构
class EmailClassification(TypedDict):
    intent: Literal["question", "bug", "billing", "feature", "complex"]
    urgency: Literal["low", "medium", "high", "critical"]
    topic: str
    summary: str


class EmailAgentState(TypedDict):
    # 原始邮件数据
    email_content: str
    sender_email: str
    email_id: str

    # 分类结果
    classification: EmailClassification | None

    # 原始搜索/API结果
    search_results: list[str] | None  # 原始文档块列表
    customer_history: dict | None  # CRM中的客户原始数据

    # 生成的内容
    draft_response: str | None
    messages: list[str] | None


# ==================== 节点函数 ====================

def read_email(state: EmailAgentState) -> dict:
    """提取并解析邮件内容"""
    return {
        "messages": [HumanMessage(content=f"正在处理邮件: {state['email_content']}")]
    }


def classify_intent(state: EmailAgentState) -> Command[Literal["search_documentation", "human_review", "draft_response", "bug_tracking"]]:
    """使用LLM对邮件意图和紧急程度进行分类，然后路由到相应节点"""

    # 创建返回 EmailClassification 字典的结构化 LLM
    structured_llm = llm.with_structured_output(EmailClassification)

    # 按需格式化提示词，不存储在状态中
    classification_prompt = f"""
    分析这封客户邮件并进行分类:

    邮件内容: {state['email_content']}
    发件人: {state['sender_email']}

    请严格按以下可选值进行分类:
    - intent（意图）: 只能是 question、bug、billing、feature、complex 之一
    - urgency（紧急程度）: 只能是 low、medium、high、critical 之一
    - topic（主题）: 用简短的英文描述邮件主题
    - summary（摘要）: 用中文简要概括邮件内容
    """

    # 直接获取结构化响应作为字典
    classification = structured_llm.invoke(classification_prompt)
    print(f"分类结果类型: {type(classification)}")
    print(f"分类结果内容: {classification}")

    # 对 LLM 返回值做映射兜底，确保路由逻辑使用标准值
    intent_mapping = {
        "question": "question", "bug": "bug", "billing": "billing",
        "feature": "feature", "complex": "complex",
        "投诉": "billing", "问题": "question", "疑问": "question",
        "缺陷": "bug", "功能": "feature", "复杂": "complex",
    }
    urgency_mapping = {
        "low": "low", "medium": "medium", "high": "high", "critical": "critical",
        "低": "low", "中": "medium", "高": "high", "紧急": "critical",
    }

    raw_intent = str(classification.get('intent', '')).lower()
    raw_urgency = str(classification.get('urgency', '')).lower()

    # 匹配映射表，未匹配到则默认为 complex / medium
    intent = next(
        (v for k, v in intent_mapping.items() if k in raw_intent),
        "complex"
    )
    urgency = next(
        (v for k, v in urgency_mapping.items() if k in raw_urgency),
        "medium"
    )

    # 根据分类确定下一个节点
    if intent == 'billing' or urgency == 'critical':
        goto = "human_review"
    elif intent in ['question', 'feature']:
        goto = "search_documentation"
    elif intent == 'bug':
        goto = "bug_tracking"
    else:
        goto = "draft_response"

    # 将分类结果作为单个字典存储在状态中（使用标准化后的值）
    classification['intent'] = intent
    classification['urgency'] = urgency
    return Command(
        update={"classification": classification},
        goto=goto
    )


def search_documentation(state: EmailAgentState) -> Command[Literal["draft_response"]]:
    """搜索知识库以获取相关信息"""

    # 根据分类构建搜索查询
    classification = state.get('classification', {})
    query = f"{classification.get('intent', '')} {classification.get('topic', '')}"

    try:
        # 在此处实现搜索逻辑
        # 存储原始搜索结果，而非格式化文本
        search_results = [
            "通过 设置 > 安全 > 修改密码 来重置密码",
            "密码长度必须至少为12个字符",
            "需包含大写字母、小写字母、数字和特殊符号"
        ]
    except SearchAPIError as e:
        # 对于可恢复的搜索错误，存储错误信息并继续
        search_results = [f"搜索暂时不可用: {str(e)}"]

    return Command(
        update={"search_results": search_results},
        goto="draft_response"
    )


def bug_tracking(state: EmailAgentState) -> Command[Literal["draft_response"]]:
    """创建或更新缺陷跟踪工单"""

    # 在缺陷跟踪系统中创建工单
    ticket_id = "BUG-12345"  # 实际应通过API创建

    return Command(
        update={
            "search_results": [f"缺陷工单 {ticket_id} 已创建"],
            "current_step": "bug_tracked"
        },
        goto="draft_response"
    )


def draft_response(state: EmailAgentState) -> Command[Literal["human_review", "send_reply"]]:
    """使用上下文生成回复，并根据质量路由"""

    classification = state.get('classification', {})

    # 按需从原始状态数据格式化上下文
    context_sections = []

    if state.get('search_results'):
        formatted_docs = "\n".join([f"- {doc}" for doc in state['search_results']])
        context_sections.append(f"相关文档:\n{formatted_docs}")

    if state.get('customer_history'):
        context_sections.append(f"客户等级: {state['customer_history'].get('tier', 'standard')}")

    # 使用格式化上下文构建提示词
    draft_prompt = f"""
    请为这封客户邮件草拟一份回复:
    {state['email_content']}

    邮件意图: {classification.get('intent', 'unknown')}
    紧急程度: {classification.get('urgency', 'medium')}

    {chr(10).join(context_sections)}

    指南:
    - 保持专业和友善的态度
    - 针对客户的具体问题进行回复
    - 在相关时引用提供的文档内容
    """

    response = llm.invoke(draft_prompt)

    # 根据紧急程度和意图判断是否需要人工审核
    needs_review = (
        classification.get('urgency') in ['high', 'critical'] or
        classification.get('intent') == 'complex'
    )

    goto = "human_review" if needs_review else "send_reply"

    return Command(
        update={"draft_response": response.content},
        goto=goto
    )


def human_review(state: EmailAgentState) -> Command[Literal["send_reply"]]:
    """使用 interrupt 暂停等待人工审核，并根据决策路由"""

    classification = state.get('classification', {})

    # interrupt() 必须放在最前面 - 它之前的任何代码在恢复时都会重新执行
    human_decision = interrupt({
        "email_id": state.get('email_id', ''),
        "original_email": state.get('email_content', ''),
        "draft_response": state.get('draft_response', ''),
        "urgency": classification.get('urgency'),
        "intent": classification.get('intent'),
        "action": "请审核并批准/编辑此回复"
    })

    # 处理人工决策
    return Command(
        update={"draft_response": human_decision.get("edited_response", state.get('draft_response', ''))},
        goto="send_reply"
    )


def send_reply(state: EmailAgentState) -> dict:
    """发送邮件回复"""
    print(f"正在发送回复: {state['draft_response'][:100]}...")
    return {}


# ==================== 构建工作流 ====================

def build_workflow() -> StateGraph:
    """构建并返回编译后的工作流图"""
    workflow = StateGraph(EmailAgentState)

    # 添加节点
    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node(
        "search_documentation",
        search_documentation,
        retry_policy=RetryPolicy(max_attempts=3)
    )
    workflow.add_node("bug_tracking", bug_tracking)
    workflow.add_node("draft_response", draft_response)
    workflow.add_node("human_review", human_review)
    workflow.add_node("send_reply", send_reply)

    # 添加边
    workflow.add_edge(START, "read_email")
    workflow.add_edge("read_email", "classify_intent")
    workflow.add_edge("send_reply", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# ==================== 主程序入口 ====================

if __name__ == "__main__":
    app = build_workflow()

    # 绘制流程图
    graph_png = app.get_graph().draw_mermaid_png()
    img = PILImage.open(io.BytesIO(graph_png))
    img.show()

    # 测试：紧急账单问题
    initial_state = {
        # "email_content": "我的订阅被扣了两次费用！这非常紧急！",
        "email_content": "我发现一个会导致反复扣款的系统恶性bug",
        "sender_email": "customer@example.com",
        "email_id": "email_123",
        "messages": []
    }

    # 使用 thread_id 运行以支持持久化
    config = {"configurable": {"thread_id": "customer_23"}}
    result = app.invoke(initial_state, config)

    if '__interrupt__' in result:
        # 图在 human_review 节点暂停，等待人工审核
        print(f"人工审核中断:{result['__interrupt__']}")

        approved = input("是否审核通过该自动回复的邮件？同意请回复Y，不同意请回复N: ")
        if approved in ("y", "Y"):
            approved = True
            edited_response = "非常抱歉给您带来了重复扣费的问题，我们已立即为您发起退款..."
        else:
            approved = False
            reject_reason = input("请输入不同意的原因: ")
            human_email_reply = input("请输入人工编写的邮件内容(参考：非常抱歉给您带来了重复扣费的问题，我们已立即为您发起退款...):")
            edited_response = reject_reason + human_email_reply
        # 提供人工输入以恢复执行
        human_response = Command(
            resume={
                "approved": approved,
                "edited_response": edited_response
            }
        )

        # 恢复执行
        final_result = app.invoke(human_response, config)
        print("邮件发送成功!")
    else:
        # 邮件已直接处理完成，无需人工审核
        print("邮件已直接处理完成，无需人工审核")
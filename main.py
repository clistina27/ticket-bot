"""
============================================================
 TicketBot - AI 工单处理 Agent
============================================================
 技术栈: LangGraph + FastAPI + DeepSeek API
 用途:   用户提交售后工单 → Agent自动分类/查询/回复

 运行方式: python main.py
 然后在浏览器打开 http://localhost:8000 使用
============================================================
"""

# ============================================================
# 第0块：导入需要的库
# ============================================================

# --- 网络请求库：用来调 DeepSeek 的 API ---
import httpx

# --- JSON 处理：解析 API 返回的数据 ---
import json

# --- 操作系统接口：读环境变量（API Key） ---
import os

# --- 数据类：定义工单的数据结构 ---
from dataclasses import dataclass, field
from typing import Optional

# --- FastAPI：用来启动网页服务 ---
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

# --- LangGraph 核心组件 ---
# StateGraph: 工作流图，定义节点的连接方式
# END: 工作流的终点标记
from langgraph.graph import StateGraph, END

# MessagesState: LangGraph 内置的状态数据结构，用来在节点之间传递消息
# AIMessage: AI 回复的消息对象
# HumanMessage: 用户发来的消息对象
# ToolMessage: 工具执行结果的消��对象
# SystemMessage: 系统提示词消息对象
from langgraph.graph.message import MessagesState
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, SystemMessage

# Command: LangGraph 新版本用来在节点中指定下一步去向的命令
from langgraph.types import Command


# ============================================================
# 第1块：配置信息
# ============================================================

# --- API 配置：从环境变量读取 DeepSeek API Key ---
# 启动前先执行: export DEEPSEEK_API_KEY="你的key"
# 或者把 key 写在 ~/.bashrc 里
LLM_BASE_URL = "https://api.deepseek.com/v1"
LLM_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "请先设置 DEEPSEEK_API_KEY 环境变量")
LLM_MODEL = "deepseek-chat"

# --- 服务端口 ---
PORT = 8001


# ============================================================
# 第2块：工具函数 —— Agent 能调用的"技能"
# ============================================================
# 这些函数就是 LangGraph 里的 Tool（工具）。
# Agent（AI）会自己判断什么时候该调用哪个工具。

def lookup_refund_policy(product_type: str) -> str:
    """
    查退换货政策
    参数 product_type: 商品类型，比如 "衣服"、"电子产品"、"食品"
    返回: 该品类的退换货规则文本
    """
    # 模拟一个退换货规则数据库（实际项目中应该查数据库或 API）
    rules = {
        "衣服": "✅ 衣服类商品支持7天无理由退货。\n条件：吊牌未拆、未水洗、不影响二次销售。",
        "电子产品": "✅ 电子产品支持15天质量问题退货。\n条件：需提供质检报告，包装配件齐全。",
        "食品": "❌ 食品类商品非质量问题不支持退货。\n如发现过期/变质，可申请退款并保留证据。",
        "默认": "ℹ️ 一般商品支持7天无理由退货，具体以商品详情页说明为准。"
    }
    # 如果传入的商品类型在规则里有，就用对应的规则
    # 否则用默认规则
    return rules.get(product_type, rules["默认"])


def lookup_order_info(order_id: str) -> str:
    """
    查订单信息
    参数 order_id: 订单编号
    返回: 该订单的详情（模拟数据）
    """
    # 模拟几个订单数据（实际项目中查数据库）
    orders = {
        "ORD2024001": "订单状态：已签收\n商品：纯棉T恤（白色）\n金额：¥89.00\n下单时间：2024-01-15",
        "ORD2024002": "订单状态：已签收\n商品：无线蓝牙耳机\n金额：¥199.00\n下单时间：2024-01-20",
        "ORD2024003": "订单状态：配送中\n商品：巧克力礼盒\n金额：¥128.00\n下单时间：2024-01-25",
    }
    return orders.get(order_id, f"未找到订单编号 {order_id}，请确认订单号是否正确。")


def escalate_to_human(reason: str) -> str:
    """
    升级到人工客服
    参数 reason: 升级原因，比如 "需要退款"、"用户投诉"
    返回: 确认信息
    """
    # 这个函数只是做个标记，实际项目中会发通知到客服系统
    return f"⚠️ 已升级到人工客服。原因：{reason}\n我们会在24小时内联系您。"


# ============================================================
# 第3块：工具定义（给 AI 看的说明书）
# ============================================================
# 这些是 OpenAI Function Calling 格式的工具定义。
# AI 会读这些描述，然后决定什么时候调用哪个工具。

TOOLS_DEF = [
    {
        "type": "function",
        "function": {
            "name": "lookup_refund_policy",
            "description": "查询某类商品的退换货政策。当你需要告诉用户退货规则时调用这个。",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_type": {
                        "type": "string",
                        "description": "商品类型，例如：衣服、电子产品、食品"
                    }
                },
                "required": ["product_type"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order_info",
            "description": "查询订单的详细信息。当用户提供了订单号时调用这个来核实。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "订单编号，例如：ORD2024001"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "将工单升级到人工客服。当用户要求退款、投诉、或者AI无法处理时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "升级原因说明"
                    }
                },
                "required": ["reason"]
            }
        }
    }
]


# ============================================================
# 第4块：工具执行器 —— 真正去运行工具函数
# ============================================================

def execute_tool(name: str, args: dict) -> str:
    """
    根据工具名称和参数，运行对应的 Python 函数
    参数:
        name: 工具名，比如 "lookup_refund_policy"
        args: 工具参数，比如 {"product_type": "衣服"}
    返回: 工具执行结果（字符串）
    """
    if name == "lookup_refund_policy":
        # 调用上面的退换货政策查询函数
        return lookup_refund_policy(args["product_type"])
    elif name == "lookup_order_info":
        # 调用上面的订单查询函数
        return lookup_order_info(args["order_id"])
    elif name == "escalate_to_human":
        # 调用上面的升级人工函数
        return escalate_to_human(args["reason"])
    else:
        # 如果调用了不存在的工具，报错
        return f"未知工具: {name}"


# ============================================================
# 第5块：LLM 调用函数 —— 跟 DeepSeek API 通信
# ============================================================

def call_llm(messages: list, tools: list = None) -> dict:
    """
    调用大模型，让 AI 回答问题或决定调用工具
    参数:
        messages: 消息列表（系统提示 + 用户消息 + 历史对话）
        tools: 工具定义列表（告诉 AI 它能用什么工具）
    返回: AI 的响应（可能是文字回复，也可能是工具调用请求）
    """
    # 准备请求体，发给 DeepSeek API
    payload = {
        "model": LLM_MODEL,           # 模型名
        "messages": messages,          # 对话历史
        "temperature": 0.7,            # 创造力（0=严谨，1=自由）
    }
    
    # 如果有工具定义，也传给 API
    if tools:
        payload["tools"] = tools
    
    # --- 发送 HTTP 请求到 DeepSeek ---
    # 用 httpx 客户端发 POST 请求
    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{LLM_BASE_URL}/chat/completions",  # API 地址
            headers={
                "Authorization": f"Bearer {LLM_API_KEY}",  # 鉴权
                "Content-Type": "application/json"
            },
            json=payload
        )
    
    # 检查是否请求成功（200 = 成功）
    if response.status_code != 200:
        raise Exception(f"API请求失败: {response.status_code} {response.text}")
    
    # 解析返回的 JSON 数据
    result = response.json()
    # API 返回的数据结构：choices[0].message 就是 AI 的回复
    return result["choices"][0]["message"]


# ============================================================
# 第6块：自定义状态类 —— 工单在流程中携带的数据
# ============================================================

@dataclass
class TicketState:
    """
    工单状态：记录了每个工单从开始到结束的全部信息
    这就是 LangGraph 中的 State（状态），在节点之间传递
    """
    messages: list = field(default_factory=list)     # 对话消息列表
    ticket_type: str = ""                             # 工单分类结果（退货/咨询/投诉/其他）
    order_id: str = ""                                # 订单号
    resolved: bool = False                            # 是否已解决
    summary: str = ""                                 # 最终回复/总结


# ============================================================
# 第7块：LangGraph 工作流节点
# ============================================================
# 每个节点是一个"处理步骤"，AI 在这些步骤之间流转。
# 就像流水线上的工位，每个工位干一件事。

def classify_node(state: TicketState) -> TicketState:
    """
    节点1: 工单分类
    职责: 读取用户消息，让 AI 判断这是什么类型的工单
    返回: 更新后的状态（带上分类结果）
    """
    # 从状态里取出最近一条用户消息
    last_user_msg = ""
    for msg in reversed(state.messages):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break
        elif isinstance(msg, dict) and msg.get("role") == "user":
            last_user_msg = msg.get("content", "")
            break
    
    # 构建系统提示词，告诉 AI 它是"分类员"
    system_prompt = """你是一个工单分类员。
你的任务是把用户的问题分类到以下类型之一，只返回类型名称，不要写别的：

- 退货：用户想退货、退款、换货
- 咨询：用户想咨询商品信息、订单状态
- 投诉：用户投诉商品质量、服务问题
- 其他：不属于以上三类

示例：
用户说："衣服有个洞我要退" → 退货
用户说："我的订单到哪了" → 咨询
用户说："你们客服态度太差了" → 投诉"""
    
    # 准备发给 AI 的消息列表
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"请分类这条用户消息：{last_user_msg}"}
    ]
    
    # 调 AI 分类（不传工具，因为分类不需要调用工具）
    reply = call_llm(messages)
    
    # 提取 AI 返回的分类结果
    classification = reply["content"].strip()
    
    # 更新状态中的 ticket_type 字段
    state.ticket_type = classification
    
    # 把分类结果也加到消息历史里（透明可追溯）
    state.messages.append(AIMessage(content=f"[系统] 工单分类完成：{classification}"))
    
    return state


def handle_node(state: TicketState) -> Command:
    """
    节点2: 工单处理
    职责: 让 AI 调用工具查规则、查订单，最终生成回复给用户
    简化版：全部用普通 dict 操作，避开 LangChain 消息对象的兼容问题
    """
    # --- 收集消息历史，统一转成 dict 格式 ---
    dict_messages = []
    
    # 遍历 state.messages 中所有消息，转成普通 dict
    for msg in state.messages:
        if hasattr(msg, 'type') and hasattr(msg, 'content'):
            # LangChain 消息对象
            raw_role = msg.type  # 'human', 'ai', 'tool', 'system'
            content = msg.content or ""
            
            # DeepSeek API 要求 role 必须是 system/user/assistant/tool
            # LangChain 的 'human' → DeepSeek 的 'user'
            # LangChain 的 'ai' → DeepSeek 的 'assistant'
            if raw_role == 'human':
                api_role = 'user'
            elif raw_role == 'ai':
                api_role = 'assistant'
            else:
                api_role = raw_role  # 'system', 'tool' 保持不变
            
            if raw_role == 'ai' and hasattr(msg, 'tool_calls') and msg.tool_calls:
                # AI 消息带工具调用
                entry = {"role": "assistant", "content": content}
                tc_list = []
                for tc in msg.tool_calls:
                    tc_list.append({
                        "id": tc.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False)
                        }
                    })
                if tc_list:
                    entry["tool_calls"] = tc_list
                dict_messages.append(entry)
            elif api_role == 'tool':
                dict_messages.append({
                    "role": "tool",
                    "content": content,
                    "tool_call_id": getattr(msg, 'tool_call_id', '')
                })
            else:
                dict_messages.append({"role": api_role, "content": content})
        elif isinstance(msg, dict):
            # 已经是字典了，直接追加
            dict_messages.append(msg)
        else:
            # 兜底：转成字符串
            dict_messages.append({"role": "user", "content": str(msg)})
    
    # 如果历史为空，取最近一条用户消息作为当前输入
    last_user_msg = ""
    for m in reversed(dict_messages):
        if m.get("role") == "user":
            last_user_msg = m["content"]
            break
    
    # 构建系统提示词
    system_prompt = """你是一个电商平台的AI客服专员，负责处理用户的售后工单。

你可以使用以下工具来帮助用户：
1. lookup_refund_policy - 查询某类商品的退换货政策
2. lookup_order_info - 查询订单详情
3. escalate_to_human - 如果用户要求退款/投诉/你无法处理，请升级到人工

工作流程：
1. 先理解用户的问题
2. 如果需要查规则，调用 lookup_refund_policy
3. 如果用户提供了订单号，调用 lookup_order_info
4. 如果问题已解决，给出清晰的回复
5. 如果无法解决或用户要求退款/升级，调用 escalate_to_human

注意：回复要友好、专业、清晰。"""
    
    # 最终消息列表（系统消息 + 历史）
    final_messages = [{"role": "system", "content": system_prompt}] + dict_messages
    
    # --- AI 思考循环 ---
    max_iterations = 5
    for i in range(max_iterations):
        reply = call_llm(final_messages, tools=TOOLS_DEF)
        
        # 检查 AI 是否想调用工具
        tool_calls = reply.get("tool_calls", [])
        
        if tool_calls:
            # AI 想调工具 → 把 AI 回复加入消息列表
            ai_entry = {"role": "assistant", "content": reply.get("content", "") or ""}
            api_tc_list = []
            for tc in tool_calls:
                tc_id = tc.get("id", "")
                fn = tc.get("function", {})
                api_tc_list.append({
                    "id": tc_id,
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}")
                    }
                })
            ai_entry["tool_calls"] = api_tc_list
            final_messages.append(ai_entry)
            
            # 把 AI 的消息也存到 state.messages 中
            state.messages.append(AIMessage(
                content=reply.get("content", "") or "",
                tool_calls=[
                    {"id": tc["id"], "name": tc["function"]["name"], 
                     "args": json.loads(tc["function"]["arguments"])}
                    for tc in tool_calls
                ]
            ))
            
            # 依次执行每个工具调用
            for tc in tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "")
                tool_args = json.loads(fn.get("arguments", "{}"))
                tc_id = tc.get("id", "")
                
                # 调用工具函数
                tool_result = execute_tool(tool_name, tool_args)
                
                # 把工具结果加入最终消息列表
                final_messages.append({
                    "role": "tool",
                    "content": tool_result,
                    "tool_call_id": tc_id
                })
                
                # 也存到 state.messages
                state.messages.append(ToolMessage(
                    content=tool_result,
                    tool_call_id=tc_id
                ))
            
            # 继续循环让 AI 基于工具结果进一步思考
            continue
        else:
            # AI 直接回复文字 → 处理完成
            ai_text = reply.get("content", "")
            state.messages.append(AIMessage(content=ai_text))
            state.resolved = True
            state.summary = ai_text
            
            return Command(
                goto=END,
                update={"messages": state.messages, "resolved": True, "summary": ai_text}
            )
    
    # 循环超时
    timeout_msg = "[系统] 处理超时，请稍后重试或联系人工客服。"
    state.messages.append(AIMessage(content=timeout_msg))
    state.summary = timeout_msg
    return Command(
        goto=END,
        update={"messages": state.messages, "resolved": False, "summary": timeout_msg}
    )


# ============================================================
# 第7.5块：新增节点 —— 投诉升级节点
# ============================================================

def escalate_node(state: TicketState) -> Command:
    """
    节点3: 投诉升级节点
    职责: 投诉类工单直接升级到人工客服，不经过 AI 处理
    """
    # 找最近一条用户消息
    last_user_msg = ""
    for msg in reversed(state.messages):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content
            break
        elif isinstance(msg, dict) and msg.get("role") == "user":
            last_user_msg = msg.get("content", "")
            break
    
    # 直接调用升级人工工具
    result = escalate_to_human(f"用户投诉：{last_user_msg[:100]}")
    
    # 把结果加入消息历史
    state.messages.append(AIMessage(content=result))
    state.resolved = True
    state.summary = result
    
    return Command(
        goto=END,
        update={"messages": state.messages, "resolved": True, "summary": result}
    )


# ============================================================
# 第7.6块：条件路由函数 —— 根据分类走不同节点
# ============================================================

def route_after_classify(state: TicketState) -> str:
    """
    条件路由函数：根据分类结果，决定下一步去哪个节点
    这是 LangGraph 中条件边（conditional edge）的核心
    返回值：目标节点名称
    """
    ticket_type = state.ticket_type
    
    if ticket_type == "投诉":
        # 投诉直接走升级人工节点
        return "escalate_node"
    else:
        # 退货/咨询/其他 都走处理节点
        return "handle_node"


# ============================================================
# 第8块：搭建 LangGraph 工作流（带条件分支）
# ============================================================

# 创建一个工作流图，状态类型用我们的 TicketState
workflow = StateGraph(TicketState)

# 注册节点：把上面写的函数注册到工作流中
workflow.add_node("classify_node", classify_node)    # 节点名: "classify_node" → 函数: classify_node
workflow.add_node("handle_node", handle_node)        # 节点名: "handle_node" → 函数: handle_node
workflow.add_node("escalate_node", escalate_node)    # 节点名: "escalate_node" → 函数: escalate_node

# 设置入口点：工作流从哪个节点开始
workflow.set_entry_point("classify_node")

# 添加条件边：分类完成后，根据 ticket_type 决定走哪个节点
# 这是 LangGraph 最核心的特性——条件路由
# route_after_classify 函数返回目标节点名
workflow.add_conditional_edges(
    "classify_node",          # 起点：分类节点
    route_after_classify,     # 路由函数：根据状态决定下一步
    {
        "handle_node": "handle_node",    # 退货/咨询/其他 → 处理节点
        "escalate_node": "escalate_node" # 投诉 → 升级人工节点
    }
)

# 添加边：处理完成后，结束
workflow.add_edge("handle_node", END)
workflow.add_edge("escalate_node", END)

# 编译工作流：生成可执行的图
agent = workflow.compile()


# ============================================================
# 第9块：创建 FastAPI 网页服务
# ============================================================

# 创建 FastAPI 应用实例
app = FastAPI(title="TicketBot - AI 工单处理 Agent")


# 处理工单的主函数
def process_ticket(user_message: str) -> dict:
    """
    处理一条用户消息，返回 AI 的回复
    参数:
        user_message: 用户发来的文字
    返回:
        dict: 包含分类结果、AI 回复、处理状态
    """
    # 创建一个新的工单状态
    initial_state = TicketState(
        messages=[HumanMessage(content=user_message)]
    )
    
    # 运行 LangGraph 工作流
    final_state = agent.invoke(initial_state)
    
    # 提取结果
    return {
        "ticket_type": final_state.get("ticket_type", ""),
        "summary": final_state.get("summary", ""),
        "resolved": final_state.get("resolved", False)
    }


# ============================================================
# 第10块：API 接口
# ============================================================

@app.post("/api/ticket")
async def handle_ticket(request: Request):
    """
    API 接口: POST /api/ticket
    接收用户发来的工单消息，返回 AI 处理结果
    """
    # 解析请求体（JSON 格式）
    data = await request.json()
    user_message = data.get("message", "")
    
    if not user_message:
        return JSONResponse(
            content={"error": "消息不能为空"},
            status_code=400
        )
    
    # 调用处理函数
    result = process_ticket(user_message)
    
    return JSONResponse(content=result)


@app.get("/", response_class=HTMLResponse)
async def index():
    """
    首页: 返回一个简洁的聊天界面 HTML 页面
    """
    return HTMLResponse(content=HTML_PAGE)


# ============================================================
# 第11块：前端页面 HTML
# ============================================================
# 这个 HTML 页面嵌在 Python 文件里，方便你直接运行。
# 它提供了:
# - 聊天输入框
# - 消息展示区域
# - 工单分类标签显示

HTML_PAGE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TicketBot - AI 工单处理</title>
    <style>
        /* ===== 全局样式 ===== */
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f0f2f5; 
            height: 100vh; 
            display: flex; 
            flex-direction: column;
            align-items: center;
        }
        
        /* ===== 顶部标题栏 ===== */
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 24px 20px;
            text-align: center;
            width: 100%;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .header h1 { font-size: 24px; margin-bottom: 4px; }
        .header p { font-size: 14px; opacity: 0.85; }
        
        /* ===== 主容器 ===== */
        .container {
            width: 100%;
            max-width: 700px;
            flex: 1;
            display: flex;
            flex-direction: column;
            padding: 20px;
        }
        
        /* ===== 消息列表区域 ===== */
        .messages {
            flex: 1;
            overflow-y: auto;
            padding: 16px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08);
            margin-bottom: 16px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            min-height: 300px;
        }
        
        /* ===== 单条消息 ===== */
        .message {
            padding: 12px 16px;
            border-radius: 12px;
            max-width: 80%;
            line-height: 1.5;
            font-size: 14px;
            animation: fadeIn 0.3s ease;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        /* 用户消息（靠右、蓝色） */
        .message.user {
            background: #667eea;
            color: white;
            align-self: flex-end;
            border-bottom-right-radius: 4px;
        }
        
        /* AI 消息（靠左、灰色） */
        .message.ai {
            background: #f0f2f5;
            color: #1a1a2e;
            align-self: flex-start;
            border-bottom-left-radius: 4px;
            white-space: pre-wrap;
        }
        
        /* ===== 工单分类标签 ===== */
        .ticket-tag {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 500;
            margin-bottom: 4px;
        }
        .ticket-tag.退货 { background: #fee2e2; color: #dc2626; }
        .ticket-tag.咨询 { background: #dbeafe; color: #2563eb; }
        .ticket-tag.投诉 { background: #fef3c7; color: #d97706; }
        .ticket-tag.其他 { background: #e5e7eb; color: #6b7280; }
        
        /* ===== 输入区域 ===== */
        .input-area {
            display: flex;
            gap: 8px;
            padding: 12px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        }
        .input-area input {
            flex: 1;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 14px;
            outline: none;
            transition: border-color 0.2s;
        }
        .input-area input:focus {
            border-color: #667eea;
        }
        .input-area button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            padding: 10px 20px;
            font-size: 14px;
            cursor: pointer;
            transition: opacity 0.2s;
        }
        .input-area button:hover { opacity: 0.9; }
        .input-area button:disabled { opacity: 0.5; cursor: not-allowed; }
        
        /* ===== 快捷问题 ===== */
        .quick-questions {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-bottom: 12px;
        }
        .quick-btn {
            padding: 6px 12px;
            border: 1px solid #e5e7eb;
            border-radius: 16px;
            background: white;
            font-size: 13px;
            color: #6b7280;
            cursor: pointer;
            transition: all 0.2s;
        }
        .quick-btn:hover {
            border-color: #667eea;
            color: #667eea;
            background: #f5f3ff;
        }
        
        /* ===== 加载动画 ===== */
        .loading {
            display: none;
            align-self: flex-start;
            padding: 12px 16px;
            background: #f0f2f5;
            border-radius: 12px;
            border-bottom-left-radius: 4px;
        }
        .loading.active { display: block; }
        .loading-dots {
            display: flex;
            gap: 4px;
        }
        .loading-dots span {
            width: 8px;
            height: 8px;
            background: #9ca3af;
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out both;
        }
        .loading-dots span:nth-child(1) { animation-delay: -0.32s; }
        .loading-dots span:nth-child(2) { animation-delay: -0.16s; }
        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }
    </style>
</head>
<body>
    <!-- 顶部标题 -->
    <div class="header">
        <h1>🎫 TicketBot</h1>
        <p>AI 工单处理 Agent · 输入问题自动分类回复</p>
    </div>
    
    <!-- 主容器 -->
    <div class="container">
        <!-- 快捷问题 -->
        <div class="quick-questions">
            <button class="quick-btn" onclick="sendQuick('我在你们店买了一件衣服发现有个洞，我要退货')">
                👕 退货
            </button>
            <button class="quick-btn" onclick="sendQuick('我的订单ORD2024002到哪了')">
                📦 查订单
            </button>
            <button class="quick-btn" onclick="sendQuick('你们这个耳机质量太差了，用了三天就坏了，我要投诉')">
                😤 投诉
            </button>
            <button class="quick-btn" onclick="sendQuick('巧克力礼盒过期了怎么办')">
                🍫 食品问题
            </button>
        </div>
        
        <!-- 消息列表 -->
        <div class="messages" id="messages">
            <div class="message ai">
                👋 你好！我是 TicketBot AI 客服助手。
                请告诉我你需要什么帮助，比如退货、查订单、投诉等。
            </div>
        </div>
        
        <!-- 加载动画 -->
        <div class="loading" id="loading">
            <div class="loading-dots">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
        
        <!-- 输入区域 -->
        <div class="input-area">
            <input type="text" id="input" placeholder="请输入你的问题..." 
                   onkeydown="if(event.key==='Enter') send()">
            <button id="sendBtn" onclick="send()">发送</button>
        </div>
    </div>
    
    <script>
        // ===== 发送消息 =====
        async function send() {
            const input = document.getElementById('input');
            const msg = input.value.trim();
            if (!msg) return;
            
            input.value = '';
            sendMessage(msg);
        }
        
        // ===== 快捷问题 =====
        function sendQuick(msg) {
            sendMessage(msg);
        }
        
        // ===== 核心发送逻辑 =====
        async function sendMessage(msg) {
            // 显示用户消息
            const messages = document.getElementById('messages');
            messages.innerHTML += `<div class="message user">${escapeHtml(msg)}</div>`;
            
            // 显示加载动画
            document.getElementById('loading').classList.add('active');
            document.getElementById('sendBtn').disabled = true;
            
            // 滚动到底部
            messages.scrollTop = messages.scrollHeight;
            
            try {
                // 调后端 API
                const response = await fetch('/api/ticket', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({message: msg})
                });
                const data = await response.json();
                
                // 隐藏加载动画
                document.getElementById('loading').classList.remove('active');
                document.getElementById('sendBtn').disabled = false;
                
                // 显示 AI 回复
                let replyHtml = '';
                
                // 如果有分类标签，先显示
                if (data.ticket_type) {
                    const tagClass = data.ticket_type;
                    replyHtml += `<span class="ticket-tag ${tagClass}">🏷️ ${data.ticket_type}</span><br>`;
                }
                
                // 显示回复内容
                replyHtml += escapeHtml(data.summary || '处理完成');
                
                messages.innerHTML += `<div class="message ai">${replyHtml}</div>`;
                messages.scrollTop = messages.scrollHeight;
                
            } catch (error) {
                document.getElementById('loading').classList.remove('active');
                document.getElementById('sendBtn').disabled = false;
                messages.innerHTML += `<div class="message ai">❌ 请求失败，请检查后端是否运行。</div>`;
            }
        }
        
        // ===== HTML 转义（防止 XSS） =====
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


# ============================================================
# 第12块：启动入口
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print("  TicketBot - AI 工单处理 Agent")
    print("=" * 50)
    print(f"  启动地址: http://localhost:{PORT}")
    print("  浏览器打开即可使用")
    print("=" * 50)
    # 启动网页服务
    uvicorn.run(app, host="0.0.0.0", port=PORT)

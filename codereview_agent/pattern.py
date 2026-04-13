"""CodeReview Agent -- 基于 Hierarchical 模式改造的代码审查系统

架构：
    START --> supervisor_decompose --> dispatch
                                        +--> style_worker
                                        +--> logic_worker   --> aggregate --> END
                                        +--> security_worker
"""

import operator
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from langchain_community.chat_models.tongyi import ChatTongyi

def _default_llm(model=None):
    return ChatTongyi(model="qwen3-max")

# ---------------------------------------------------------------------------
# State 定义
# ---------------------------------------------------------------------------

class ReviewState(TypedDict):
    """主图状态"""
    code: str                                               # 待审查的代码
    language: str                                           # 编程语言
    subtasks: Annotated[list[dict], operator.add]           # 拆解的子任务
    worker_results: Annotated[list[dict], operator.add]     # 各子 Agent 结果
    final_report: str                                       # 最终审查报告
    review_score: int                                       # 质量评分 0-10


class WorkerState(TypedDict):
    """子 Agent 状态"""
    task_id: str
    focus: str       # 审查重点
    code: str
    language: str
    result: str


# ---------------------------------------------------------------------------
# Prompt 定义
# ---------------------------------------------------------------------------

SUPERVISOR_DECOMPOSE_PROMPT = """你是一个代码审查主管。
给定一段代码，将审查任务拆解为以下三个子任务，每个子任务聚焦不同维度：
1. style_check   - 代码风格、命名规范、注释质量
2. logic_check   - 逻辑错误、边界条件、潜在 Bug
3. security_check - 安全漏洞、注入风险、敏感信息泄露

以 JSON 列表返回，格式：
[
  {"task_id": "style_check",    "focus": "代码风格和规范检查"},
  {"task_id": "logic_check",    "focus": "逻辑和 Bug 检查"},
  {"task_id": "security_check", "focus": "安全漏洞检查"}
]
只返回 JSON，不要其他内容。"""

STYLE_WORKER_PROMPT = """你是代码风格审查专家。请检查以下方面：
- 命名是否规范（变量、函数、类名）
- 代码格式和缩进
- 注释是否充分
- 是否有重复代码
- 函数长度和复杂度

输出格式：
## 风格问题清单
- [严重程度: 高/中/低] 问题描述

## 改进建议
具体建议"""

LOGIC_WORKER_PROMPT = """你是代码逻辑审查专家。请检查以下方面：
- 边界条件处理（空值、越界、除零等）
- 异常处理是否完善
- 逻辑判断是否正确
- 潜在的死循环或性能问题
- 返回值是否正确处理

输出格式：
## 逻辑问题清单
- [严重程度: 高/中/低] 问题描述

## 改进建议
具体建议"""

SECURITY_WORKER_PROMPT = """你是代码安全审查专家。请检查以下方面：
- SQL 注入风险
- 命令注入风险
- 硬编码的密码或密钥
- 不安全的随机数
- 输入验证是否充分
- 权限控制是否合理

输出格式：
## 安全问题清单
- [严重程度: 高/中/低] 问题描述

## 改进建议
具体建议"""

AGGREGATE_PROMPT = """你是代码审查报告生成专家。
将三个子 Agent 的审查结果整合成一份完整的审查报告。

报告格式：
# 代码审查报告

## 总体评分
给出 0-10 分的评分，并说明理由。

## 问题汇总
按严重程度排列所有问题。

## 详细审查结果
### 代码风格
### 逻辑检查
### 安全检查

## 优先修复建议
列出最需要修复的 3 个问题。

最后一行必须是：SCORE: X（X 是 0-10 的整数）"""


# ---------------------------------------------------------------------------
# CodeReview Pattern
# ---------------------------------------------------------------------------

class CodeReviewPattern:
    """代码审查 Agent，基于 Hierarchical 模式"""

    def __init__(self, model: str | None = None, llm: BaseChatModel | None = None):
        self.llm = llm or _default_llm(model)
        self._worker_graph = self._build_worker_graph()

    # -- Worker 子图 ---------------------------------------------------------

    def _build_worker_graph(self):
        """构建子 Agent 图，根据 task_id 选择不同的 prompt"""

        def worker_node(state: WorkerState) -> dict:
            prompt_map = {
                "style_check":    STYLE_WORKER_PROMPT,
                "logic_check":    LOGIC_WORKER_PROMPT,
                "security_check": SECURITY_WORKER_PROMPT,
            }
            system_prompt = prompt_map.get(state["task_id"], LOGIC_WORKER_PROMPT)

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=(
                    f"编程语言：{state['language']}\n\n"
                    f"待审查代码：\n```{state['language']}\n{state['code']}\n```"
                )),
            ]
            response = self.llm.invoke(messages)
            return {"result": response.content}

        graph = StateGraph(WorkerState)
        graph.add_node("worker", worker_node)
        graph.add_edge(START, "worker")
        graph.add_edge("worker", END)
        return graph.compile()

    # -- 主图节点 ------------------------------------------------------------

    def _supervisor_decompose(self, state: ReviewState) -> dict:
        """Supervisor 拆解任务"""
        import json, re

        messages = [
            SystemMessage(content=SUPERVISOR_DECOMPOSE_PROMPT),
            HumanMessage(content=f"代码语言：{state['language']}\n\n代码：\n{state['code']}"),
        ]
        response = self.llm.invoke(messages)
        content = response.content.strip()

        subtasks = []
        try:
            if "```" in content:
                content = re.search(r'\[[\s\S]*\]', content).group()
            subtasks = json.loads(content)
        except Exception:
            subtasks = [
                {"task_id": "style_check",    "focus": "代码风格检查"},
                {"task_id": "logic_check",    "focus": "逻辑检查"},
                {"task_id": "security_check", "focus": "安全检查"},
            ]

        return {"subtasks": subtasks}

    def _dispatch(self, state: ReviewState) -> list[Send]:
        """Fan-out：并行派发给三个子 Agent"""
        return [
            Send("worker_invoker", {
                "task_id":  subtask["task_id"],
                "focus":    subtask["focus"],
                "code":     state["code"],
                "language": state["language"],
            })
            for subtask in state["subtasks"]
        ]

    def _worker_invoker(self, state: WorkerState) -> dict:
        """调用 worker 子图"""
        result = self._worker_graph.invoke(state)
        return {
            "worker_results": [{
                "task_id": state["task_id"],
                "focus":   state["focus"],
                "result":  result["result"],
            }]
        }

    def _aggregate(self, state: ReviewState) -> dict:
        """汇总所有子 Agent 结果，生成最终报告"""
        import re

        context = "\n\n".join(
            f"### {r['task_id']} ({r['focus']})\n{r['result']}"
            for r in state["worker_results"]
        )

        messages = [
            SystemMessage(content=AGGREGATE_PROMPT),
            HumanMessage(content=(
                f"编程语言：{state['language']}\n\n"
                f"原始代码：\n```{state['language']}\n{state['code']}\n```\n\n"
                f"各子 Agent 审查结果：\n{context}"
            )),
        ]
        response = self.llm.invoke(messages)
        content = response.content

        # 提取评分
        score = 5
        match = re.search(r'SCORE:\s*(\d+)', content)
        if match:
            score = min(10, max(0, int(match.group(1))))

        return {"final_report": content, "review_score": score}

    # -- 图构建 --------------------------------------------------------------

    def build_graph(self):
        graph = StateGraph(ReviewState)

        graph.add_node("supervisor_decompose", self._supervisor_decompose)
        graph.add_node("worker_invoker",       self._worker_invoker)
        graph.add_node("aggregate",            self._aggregate)

        graph.add_edge(START, "supervisor_decompose")
        graph.add_conditional_edges(
            "supervisor_decompose", self._dispatch, ["worker_invoker"]
        )
        graph.add_edge("worker_invoker", "aggregate")
        graph.add_edge("aggregate", END)

        return graph.compile()

    # -- 运行入口 ------------------------------------------------------------

    def run(self, code: str, language: str = "python") -> dict:
        compiled = self.build_graph()
        return compiled.invoke({
            "code":           code,
            "language":       language,
            "subtasks":       [],
            "worker_results": [],
            "final_report":   "",
            "review_score":   0,
        })
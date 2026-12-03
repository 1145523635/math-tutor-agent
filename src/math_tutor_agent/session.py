import asyncio
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol

from .equation import MAX_EQUATION_LENGTH, Equation, EquationError, looks_like_equation, parse_equation

StepStatus = Literal["unverified", "equivalent", "not_equivalent", "completed"]
StrategySource = Literal["rule", "model"]

_HINTS = {
    "combine": "先看含 x 的项。能不能把它们移到等号同一侧，再合并同类项？",
    "constant": "观察与 x 在同一侧的常数项。要消掉它，等式两边应该做同一个什么运算？",
    "coefficient": "现在看看 x 的系数。怎样让它变成 1，并让等式两边保持相等？",
    "isolate": "再化简一下，能把方程写成一侧只有 x、另一侧只有数的形式吗？",
    "balance": "对照最近一条确认过的等式，检查等号两边是否做了同一个运算。",
    "try_step": "先写一步你想到的等式，我可以帮你核对这一行。",
    "explain": "想一想这一步用了等式的哪条性质，再用同一条性质试试下一步。",
}


@dataclass(frozen=True, slots=True)
class HintContext:
    """仅包含学生已看到的内容与允许选择的提示。"""

    problem: str
    last_verified: str
    student_input: str
    status: StepStatus
    options: dict[str, str]


class HintPolicy(Protocol):
    async def choose(self, context: HintContext) -> str | None: ...


@dataclass(frozen=True, slots=True)
class TutorReply:
    text: str
    status: StepStatus
    strategy: str
    source: StrategySource = "rule"

    @property
    def completed(self) -> bool:
        return self.status == "completed"


def _next_hint(equation: Equation) -> str:
    """按最近确认等式的结构选出当前可练习的运算。"""
    left, right = equation.left, equation.right
    if left.coefficient and right.coefficient:
        return "combine"
    x_side = left if left.coefficient else right
    if x_side.constant:
        return "constant"
    if x_side.coefficient != 1:
        return "coefficient"
    return "isolate"


def _opposite_operation(value: Fraction, *, variable: bool = False) -> str:
    """描述在等式两边消去指定项所需的运算。"""
    magnitude = abs(value)
    term = str(magnitude)
    if variable:
        if magnitude == 1:
            term = "x"
        elif magnitude.denominator != 1:
            term = f"({magnitude})x"
        else:
            term = f"{magnitude}x"
    return f"{'减去' if value > 0 else '加上'} {term}"


def _concrete_hint(equation: Equation, strategy: str, student_input: str) -> str:
    """用当前等式给出可执行的一步提示。"""
    if strategy == "combine":
        operation = _opposite_operation(equation.right.coefficient, variable=True)
    elif strategy == "constant":
        x_side = equation.left if equation.left.coefficient else equation.right
        operation = _opposite_operation(x_side.constant)
    elif strategy == "coefficient":
        x_side = equation.left if equation.left.coefficient else equation.right
        operation = f"除以 {x_side.coefficient}"
    else:
        return "先合并含 x 的同类项并化简常数，再把等号两边分别写出来。"

    uses_transposition = strategy in ("constant", "combine") and "移项" in student_input
    acknowledgment = "可以用移项。" if uses_transposition else ""
    return f"{acknowledgment}等式两边都{operation}，请写出变形后的等式。"


class MathTutorSession:
    """一题一会话。逐行核对等式，并把下一步留给学生。"""

    def __init__(self, problem: str, policy: HintPolicy | None = None) -> None:
        equation = parse_equation(problem)
        solution = equation.solution
        if solution is None:
            raise EquationError("请输入有唯一解的一元一次方程。")
        self._problem = equation
        self._solution = solution
        self._latest = equation
        self._policy = policy
        self._steps: deque[str] = deque(maxlen=4)
        # 同一条已确认等式上的提示层级。
        self._hint_level = 0
        self._finished: TutorReply | None = None
        self._turn_lock = asyncio.Lock()

    @property
    def problem(self) -> str:
        return self._problem.text

    async def respond(self, student_input: str) -> TutorReply:
        """按输入顺序处理每轮，并返回一条可直接展示的反馈。"""
        async with self._turn_lock:
            if self._finished is not None:
                return self._finished
            return await self._respond(student_input.strip())

    async def _respond(self, text: str) -> TutorReply:
        if len(text) > MAX_EQUATION_LENGTH:
            return TutorReply("请一次输入一条简短的等式或问题。", "unverified", "rewrite")

        equation = None
        status: StepStatus = "unverified"
        prefix = ""
        if looks_like_equation(text):
            try:
                equation = parse_equation(text)
            except EquationError:
                return TutorReply(
                    "这一步暂时无法核对。请只写一条关于 x 的等式，检查括号和运算符。",
                    status,
                    "rewrite",
                )
            if equation.solution != self._solution:
                status, prefix = "not_equivalent", "这一步与已确认的等式不等价。"
            elif equation.isolated:
                return self._complete()
            else:
                status, prefix = "equivalent", "这一步与原方程等价。"

        verified = equation if status == "equivalent" and equation is not None else self._latest
        advanced = "".join(verified.text.split()) != "".join(self._latest.text.split())
        level = 0 if advanced else self._hint_level
        strategy = _next_hint(verified)
        if level == 0 and "移项" in text and strategy in ("constant", "combine"):
            level = 1

        if level == 0:
            reply = await self._initial_hint(verified, text, status, strategy)
        elif level == 1:
            reply = TutorReply(_concrete_hint(verified, strategy, text), status, "apply_operation")
        elif level == 2:
            reply = TutorReply(
                "先把这一步的运算写出来，可以等下一轮再算。发给我你写的那一行。",
                status,
                "write_operation",
            )
        else:
            reply = TutorReply("把你已经写出的一行等式发给我，我来帮你核对。", status, "await_attempt")

        if advanced:
            self._latest = verified
            self._steps.append(verified.text)
        self._hint_level = min(level + 1, 3)
        return TutorReply(prefix + reply.text, reply.status, reply.strategy, reply.source)

    async def _initial_hint(
        self, equation: Equation, text: str, status: StepStatus, default: str
    ) -> TutorReply:
        alternative = {
            "unverified": "try_step",
            "equivalent": "explain",
            "not_equivalent": "balance",
        }[status]
        options = {key: _HINTS[key] for key in (default, alternative)}
        context = HintContext(self.problem, equation.text, text, status, options)
        choice = await self._policy.choose(context) if self._policy is not None else None
        if choice is not None and choice in options:
            return TutorReply(options[choice], status, choice, "model")
        return TutorReply(options[default], status, default)

    def _complete(self) -> TutorReply:
        answer = f"x = {self._solution}"
        steps = " → ".join((self.problem, *self._steps, answer))
        self._finished = TutorReply(
            f"答案正确，{answer}。回顾已确认的等式\n{steps}",
            "completed",
            "recap",
        )
        return self._finished

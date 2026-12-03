import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

MAX_EQUATION_LENGTH = 256
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_TOKEN = re.compile(rf"{_NUMBER.pattern}|\S")
_SYMBOLS = str.maketrans({"−": "-", "×": "*", "÷": "/"})


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_SYMBOLS).strip().lower()


def looks_like_equation(text: str) -> bool:
    """识别以算式开头、包含等号的一步作答。"""
    text = _normalize(text)
    return "=" in text and text[0] in "0123456789x(+-."


class EquationError(ValueError):
    """输入不属于支持的方程格式。"""


@dataclass(frozen=True, slots=True)
class _Linear:
    coefficient: Fraction
    constant: Fraction

    def __add__(self, other: "_Linear") -> "_Linear":
        return _Linear(self.coefficient + other.coefficient, self.constant + other.constant)

    def __neg__(self) -> "_Linear":
        return _Linear(-self.coefficient, -self.constant)

    def __mul__(self, other: "_Linear") -> "_Linear":
        if self.coefficient and other.coefficient:
            raise EquationError("只支持一元一次方程。")
        return _Linear(
            self.coefficient * other.constant + other.coefficient * self.constant,
            self.constant * other.constant,
        )

    def __truediv__(self, other: "_Linear") -> "_Linear":
        if other.coefficient or not other.constant:
            raise EquationError("除数必须为非零常数。")
        return _Linear(self.coefficient / other.constant, self.constant / other.constant)


@dataclass(frozen=True, slots=True)
class Equation:
    text: str
    left_text: str
    right_text: str
    left: _Linear
    right: _Linear

    @property
    def solution(self) -> Fraction | None:
        """全体解为单个有理数时，返回该数。"""
        coefficient = self.left.coefficient - self.right.coefficient
        if coefficient:
            return (self.right.constant - self.left.constant) / coefficient
        return None

    @property
    def isolated(self) -> bool:
        """答案格式为 x 在一侧，另一侧只有常数表达式。"""
        return (
            (self.left_text == "x" and "x" not in self.right_text)
            or (self.right_text == "x" and "x" not in self.left_text)
        )


class _Parser:
    def __init__(self, text: str) -> None:
        self._tokens = _TOKEN.findall(text)
        self._index = 0

    def _peek(self) -> str:
        return self._tokens[self._index] if self._index < len(self._tokens) else ""

    def _take(self) -> str:
        token = self._peek()
        if not token:
            raise EquationError("表达式不完整。")
        self._index += 1
        return token

    def parse(self) -> _Linear:
        value = self._sum()
        if self._peek():
            raise EquationError("等式包含无法识别的表达式。")
        return value

    def _sum(self) -> _Linear:
        value = self._product()
        while self._peek() in ("+", "-"):
            op = self._take()
            other = self._product()
            value = value + (other if op == "+" else -other)
        return value

    def _product(self) -> _Linear:
        value = self._atom()
        while (op := self._peek()) in ("*", "/", "x", "("):
            if op in ("*", "/"):
                self._take()
            other = self._atom()
            value = value / other if op == "/" else value * other
        return value

    def _atom(self) -> _Linear:
        token = self._take()
        if token in ("+", "-"):
            value = self._atom()
            return value if token == "+" else -value
        if token == "(":
            value = self._sum()
            if self._take() != ")":
                raise EquationError("括号没有配对。")
            return value
        if token == "x":
            return _Linear(Fraction(1), Fraction(0))
        if _NUMBER.fullmatch(token):
            return _Linear(Fraction(0), Fraction(token))
        raise EquationError("只支持 x、数字和常用算术运算。")


def parse_equation(text: str) -> Equation:
    """将方程两侧解析为 ax+b，避免执行用户输入。"""
    if len(text) > MAX_EQUATION_LENGTH:
        raise EquationError(f"等式最多 {MAX_EQUATION_LENGTH} 个字符。")
    text = _normalize(text)
    if text.count("=") != 1:
        raise EquationError("请一次写一条含等号的方程。")
    left, right = (side.strip() for side in text.split("="))
    return Equation(text, left, right, _Parser(left).parse(), _Parser(right).parse())

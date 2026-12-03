# Math Tutor Agent

一个练习一元一次方程的多轮 Python 辅导 Agent。学生每次写一步，Agent 用精确分数核对两行
是否等价，再给一个提示。学生主动索要答案时也会收到提示。写出正确答案后，会话确认结果并回顾
近期已核对的步骤。

## 安装与离线练习

需要 Python 3.11 或更新版本。进入项目目录，在终端执行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
math-tutor-agent --mock "2x + 3 = 11"
```

试着先写 `2x=14`，看看老师会提醒你检查什么。然后输入 `2x=8` 和 `x=4` 完成练习。
也可以输入「我卡住了」索要提示，或用 `/退出` 结束会话。

在同一步卡住时可以继续问。比如输入「我不知道」再问「移项？」，老师会从一般提示推进到
「等式两边都减去 3」，然后请你自己写出变形后的等式。

- 题目用 x 表示未知量，须有唯一解。支持整数、小数、分数、括号和 `2x` 这样的隐式乘法。
- 一次输入一条等式。分数系数推荐写成 `(1/2)x`，最终答案写成 `x=4` 这样的形式。
- 没有配置模型时，命令行默认使用规则提示。`--mock` 可以在已有模型配置时强制离线练习。

## 连接 AiHubMix 或其他兼容模型

将 `.env.example` 复制为 `.env`，填入下列环境变量。API Key 用平台发给你的值。

```dotenv
MATH_MODEL_BASE_URL='https://aihubmix.com/v1'
MATH_MODEL_ID='填写平台的上游模型 ID'
MATH_MODEL_API_KEY='填写实际 API Key'
```

在当前 shell 加载配置，再启动辅导。

```bash
set -a
source .env
set +a
math-tutor-agent "2x + 3 = 11"
```

每步的首层提示可由模型从允许的教学策略中选一个 ID，程序用对应的模板回复。同一步的后续提示
由本地规则逐层细化。发送给模型的数据包括题目、最近
确认的等式、学生这轮输入、核对状态和可选提示。私下计算的标准答案保存在会话内。模型超时、
接口错误或给出无效策略时，程序继续用规则提示。

## 在 Python 中调用

```python
import asyncio

from math_tutor_agent import MathTutorSession


async def main():
    session = MathTutorSession("2x + 3 = 11")
    for step in ["2x=14", "2x=8", "x=4"]:
        reply = await session.respond(step)
        print(reply.status, reply.text)
        if reply.completed:
            break


asyncio.run(main())
```

应用可以将 `OpenAIHintPolicy` 传给会话的 `policy` 参数，以启用模型策略。这个策略接受调用方
管理的 `httpx.AsyncClient` 和平台连接配置。回复的 `source` 标明采用了规则还是模型的选择。

## 测试

```bash
python -m unittest discover -s tests -v
```

测试涵盖步骤等价、结束状态、离线与模型策略、请求超时和无效策略回退。

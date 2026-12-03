import argparse
import asyncio
import os
import sys

import httpx

from .model import OpenAIHintPolicy
from .session import MathTutorSession


def _run_session(
    runner: asyncio.Runner, problem: str, policy: OpenAIHintPolicy | None
) -> None:
    session = MathTutorSession(problem, policy)
    print(f"题目 {session.problem}")
    print("老师｜请写下你的第一步。卡住时可以问我要提示。")
    while True:
        try:
            text = input("你｜" if sys.stdin.isatty() else "")
        except EOFError:
            return
        if text.strip() == "/退出":
            return
        reply = runner.run(session.respond(text))
        print(f"老师｜{reply.text}", flush=True)
        if reply.completed:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="逐步练习求解一元一次方程。")
    parser.add_argument("problem", help='一条方程，例如 "2x + 3 = 11"')
    parser.add_argument("--mock", action="store_true", help="只使用离线规则提示")
    args = parser.parse_args()

    base_url = os.environ.get("MATH_MODEL_BASE_URL", "").strip()
    model_id = os.environ.get("MATH_MODEL_ID", "").strip()
    try:
        with asyncio.Runner() as runner:
            if args.mock or not (base_url and model_id):
                print("使用离线规则提示。", file=sys.stderr)
                _run_session(runner, args.problem, None)
            else:
                client = httpx.AsyncClient(trust_env=False)
                try:
                    policy = OpenAIHintPolicy(
                        client,
                        base_url=base_url,
                        model_id=model_id,
                        api_key=os.environ.get("MATH_MODEL_API_KEY", "").strip(),
                    )
                    print("已加载模型配置。每步的首层提示可由模型选择。", file=sys.stderr)
                    _run_session(runner, args.problem, policy)
                finally:
                    runner.run(client.aclose())
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已退出辅导。", file=sys.stderr)
        return 130
    return 0

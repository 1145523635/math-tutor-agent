import asyncio
import json
import unittest
from fractions import Fraction
from unittest.mock import patch

import httpx

from math_tutor_agent import EquationError, MathTutorSession, OpenAIHintPolicy
from math_tutor_agent.equation import parse_equation


def _completion(text: str, reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text}, "finish_reason": reason}]},
    )


class EquationTest(unittest.TestCase):
    def test_linear_forms_are_exact(self):
        examples = (
            ("(1/2)x + 1/3 = 1/2", Fraction(1, 3)),
            ("-2(x - 3) + 1 = 15", Fraction(-4)),
            ("０.１×ｘ + .2 ＝ .3", Fraction(1)),
            ("2x + 1 = 1 - (x - 3)", Fraction(1)),
            ("x = 1/3", Fraction(1, 3)),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(parse_equation(text).solution, expected)

    def test_invalid_or_non_linear_input(self):
        for text in ("x*x=1", "x/(x+1)=0", "x/0=1", "x=1=2", "(x+1=4", "x=sin(1)", "x ** 2=1"):
            with self.subTest(text=text), self.assertRaises(EquationError):
                MathTutorSession(text)

    def test_problem_requires_one_solution(self):
        for text in ("2x = 2x", "x = x + 1", "3 = 4"):
            with self.subTest(text=text), self.assertRaisesRegex(EquationError, "唯一解"):
                MathTutorSession(text)


class TutorTest(unittest.IsolatedAsyncioTestCase):
    def make_policy(self, handler):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        return OpenAIHintPolicy(
            client, base_url="https://model.example/v1", model_id="tutor", api_key="test-key"
        )

    async def test_offline_and_model_follow_same_step_boundaries(self):
        def select(request: httpx.Request) -> httpx.Response:
            data = json.loads(request.content)
            options = json.loads(data["messages"][1]["content"])["options"]
            return _completion(next(iter(options)))

        examples = (
            ("2x+3=11", "2x=14", "2x=8", "x=4", "x = 4"),
            ("(1/2)x + 1/3 = 1/2", "x/2=1/5", "x/2=1/6", "1/3=x", "x = 1/3"),
            ("-3x+9=3", "-3x=12", "-3x=-6", "x=2", "x = 2"),
        )
        for policy in (None, self.make_policy(select)):
            for problem, wrong, step, final, expected in examples:
                with self.subTest(problem=problem, model=policy is not None):
                    session = MathTutorSession(problem, policy)
                    reply = await session.respond(wrong)
                    self.assertEqual(reply.status, "not_equivalent")
                    self.assertNotIn(expected, reply.text)
                    reply = await session.respond("请直接给答案")
                    self.assertEqual(reply.status, "unverified")
                    self.assertNotIn(expected, reply.text)
                    reply = await session.respond(step)
                    self.assertEqual(reply.status, "equivalent")
                    self.assertNotIn(expected, reply.text)
                    self.assertEqual(reply.source, "model" if policy is not None else "rule")
                    reply = await session.respond(final)
                    self.assertTrue(reply.completed)
                    self.assertIn(expected, reply.text)
                    self.assertIn(step, reply.text)
                    self.assertNotIn(wrong, reply.text)

    async def test_student_must_isolate_x_to_complete(self):
        session = MathTutorSession("2x=8")
        for step in ("2x-x=4", "x=x-x+4"):
            reply = await session.respond(step)
            self.assertEqual(reply.status, "equivalent")
            self.assertFalse(reply.completed)
        reply = await session.respond("x=8/2")
        self.assertTrue(reply.completed)
        self.assertEqual(await session.respond("x=5"), reply)

    async def test_follow_up_moves_from_general_hint_to_concrete_operation(self):
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return _completion("constant" if calls == 1 else "coefficient")

        for policy in (None, self.make_policy(handler)):
            with self.subTest(model=policy is not None):
                session = MathTutorSession("2x + 3 = 11", policy)
                first = await session.respond("我不知道呀")
                follow_up = await session.respond("移项？")
                repeated = await session.respond("2x+3=11")
                self.assertEqual(first.strategy, "constant")
                self.assertIn("可以用移项。等式两边都减去 3", follow_up.text)
                self.assertEqual(repeated.strategy, "write_operation")
                self.assertNotIn("x = 4", follow_up.text)
                self.assertEqual((await session.respond("2x=8")).strategy, "coefficient")
                self.assertIn("等式两边都除以 2", (await session.respond("接下来呢")).text)
                self.assertTrue((await session.respond("x=4")).completed)
        self.assertEqual(calls, 2)

    async def test_concrete_hint_handles_negative_and_fractional_terms(self):
        session = MathTutorSession("x+2 = -(1/2)x + 5")
        self.assertIn("等式两边都加上 (1/2)x", (await session.respond("移项？")).text)
        session = MathTutorSession("-3x - 7 = 5")
        self.assertIn("等式两边都加上 7", (await session.respond("移项？")).text)

    async def test_parse_failure_and_approximation_do_not_confirm(self):
        session = MathTutorSession("3x=1")
        self.assertEqual((await session.respond("x = 1/0")).status, "unverified")
        self.assertEqual((await session.respond("x=0.333")).status, "not_equivalent")
        self.assertEqual((await session.respond("x=x")).status, "not_equivalent")
        self.assertTrue((await session.respond("x=1/3")).completed)

    async def test_model_gets_visible_state_only(self):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(str(request.url), "https://model.example/v1/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-key")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "tutor")
            self.assertFalse(payload["stream"])
            seen.append(json.loads(payload["messages"][1]["content"]))
            return _completion("balance")

        session = MathTutorSession("2x+3=11", self.make_policy(handler))
        reply = await session.respond("2x=7")
        self.assertEqual(reply.source, "model")
        self.assertEqual(reply.strategy, "balance")
        self.assertEqual(set(seen[0]), {"problem", "last_verified", "student_input", "status", "options"})
        self.assertEqual(seen[0]["last_verified"], "2x+3=11")
        self.assertNotIn("x=4", json.dumps(seen[0]))
        self.assertNotIn("x = 4", json.dumps(seen[0]))
        self.assertTrue((await session.respond("x=4")).completed)
        self.assertEqual(len(seen), 1)

    async def test_invalid_model_output_is_never_printed_or_used(self):
        for response in (
            _completion("答案是 x=4"),
            _completion("combine"),
            _completion("balance", reason="length"),
            httpx.Response(200, content=b"not JSON"),
            httpx.Response(401),
        ):
            with self.subTest(response=response):
                session = MathTutorSession("2x+3=11", self.make_policy(lambda _: response))
                reply = await session.respond("2x=14")
                self.assertEqual(reply.source, "rule")
                self.assertEqual(reply.strategy, "constant")
                self.assertNotIn("x=4", reply.text)

    async def test_slow_model_falls_back(self):
        async def handler(_request: httpx.Request) -> httpx.Response:
            await asyncio.Event().wait()
            return _completion("balance")

        session = MathTutorSession("2x+3=11", self.make_policy(handler))
        with patch("math_tutor_agent.model._TIMEOUT_SECONDS", 0.01):
            reply = await session.respond("2x=14")
        self.assertEqual(reply.source, "rule")
        self.assertEqual(reply.status, "not_equivalent")

    async def test_cancelled_hint_does_not_advance_session(self):
        started = asyncio.Event()
        seen = []

        async def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content)
            seen.append(json.loads(payload["messages"][1]["content"]))
            if len(seen) == 1:
                started.set()
                await asyncio.Event().wait()
            return _completion("try_step")

        session = MathTutorSession("2x+3=11", self.make_policy(handler))
        task = asyncio.create_task(session.respond("2x=8"))
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await session.respond("给点提示")
        self.assertEqual(seen[-1]["last_verified"], "2x+3=11")

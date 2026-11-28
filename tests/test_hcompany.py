import json
import unittest

from skillforge.hcompany import (
    HCompanyAPIError,
    HCompanyClient,
    actions_from_events,
    answer_from_events,
    canonical_h_action_args,
    h_skill_spec,
    normalize_element_text,
    live_view_url,
    message_text,
    trajectory_from_session,
)
from skillforge.models import Skill, Action


def response(value, status=200):
    return status, {}, json.dumps(value).encode("utf-8")


class FakeTransport:
    def __init__(self, routes):
        self.routes = list(routes)
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body))
        if not self.routes:
            raise AssertionError("unexpected call {} {}".format(method, url))
        return self.routes.pop(0)


class HCompanyClientTests(unittest.TestCase):
    def test_create_session_uses_documents_endpoint_and_hides_key_from_errors(self):
        transport = FakeTransport([
            response({"id": "session-1", "status": {"status": "pending"}}, status=201)
        ])
        client = HCompanyClient(api_key="hk-test", transport=transport)

        session = client.create_session(
            {"agent": "h/web-surfer-flash", "messages": "do it"},
            workflow_type="skillforge-demo",
        )

        self.assertEqual(session["id"], "session-1")
        method, url, headers, body = transport.calls[0]
        self.assertEqual(method, "POST")
        self.assertTrue(url.endswith("/sessions?workflow_type=skillforge-demo"))
        self.assertEqual(headers["Authorization"], "Bearer hk-test")
        self.assertEqual(json.loads(body.decode()), {"agent": "h/web-surfer-flash", "messages": "do it"})

    def test_list_events_walks_pages(self):
        transport = FakeTransport([
            response({"items": [{"type": "one"}], "total": 2, "page": 1}),
            response({"items": [{"type": "two"}], "total": 2, "page": 2}),
        ])
        client = HCompanyClient(api_key="hk-test", transport=transport)

        events = client.list_events("abc", page_size=1)

        self.assertEqual([event["type"] for event in events], ["one", "two"])
        self.assertIn("page=1", transport.calls[0][1])
        self.assertIn("page=2", transport.calls[1][1])

    def test_api_error_contains_status_not_secret(self):
        transport = FakeTransport([(422, {}, b'{"detail":"bad request"}')])
        client = HCompanyClient(api_key="hk-should-not-appear", transport=transport)
        with self.assertRaises(HCompanyAPIError) as raised:
            client.get_session("abc")
        self.assertEqual(raised.exception.status, 422)
        self.assertIn("bad request", str(raised.exception))
        self.assertNotIn("hk-should-not-appear", str(raised.exception))

    def test_wait_for_session_accepts_terminal_idle(self):
        transport = FakeTransport([
            response({"id": "s", "status": {"status": "running"}}),
            response({"id": "s", "status": {"status": "idle"}}),
        ])
        client = HCompanyClient(api_key="hk-test", transport=transport)
        session = client.wait_for_session("s", timeout_s=10, poll_s=0, sleep=lambda _: None)
        self.assertEqual(session["status"]["status"], "idle")


class HConversionTests(unittest.TestCase):
    def test_actions_preserve_exact_tool_names_and_deduplicate_results(self):
        events = [
            {"type": "AgentEvent", "data": {"kind": "policy_event", "tool_reqs": [
                {"tool_name": "click", "args": {"x": 1}, "id": "a"}
            ]}},
            {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
                "tool_name": "click", "args": {"x": 1}, "id": "a"
            }, "result": {}}},
            {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
                "tool_name": "click", "args": {"x": 1}, "id": "a"
            }, "result": {}}},
            {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
                "tool_name": "type_text", "args": {"text": "hello"}, "id": "b"
            }, "result": {}}},
            {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
                "tool_name": "answer", "args": {"content": "done"}, "id": "c"
            }, "result": {}}},
        ]

        actions = actions_from_events(events)

        self.assertEqual([action.kind for action in actions], ["click", "type_text"])
        self.assertEqual(actions[1].args, {"text": "hello"})

    def test_h_action_normalization_removes_coordinate_and_label_noise(self):
        self.assertEqual(
            normalize_element_text("Wikipedia search input box"),
            "wikipedia search",
        )
        self.assertEqual(
            normalize_element_text("Wikipedia search in center of page"),
            "wikipedia search",
        )
        self.assertEqual(
            canonical_h_action_args(
                {"element": "Wikipedia search box", "x": 0.475, "y": 0.41, "text": "Linux"},
            ),
            {"element": "wikipedia search", "text": "Linux"},
        )
        self.assertEqual(
            canonical_h_action_args(
                {"element": "Wikipedia search box", "x": 0.475},
                strip_coordinates=False,
                normalize_elements=False,
            ),
            {"element": "Wikipedia search box", "x": 0.475},
        )

    def test_trajectory_uses_session_metadata_and_answer(self):
        session = {
            "id": "11111111-2222-3333-4444-555555555555",
            "latest_answer": "done",
            "request": {
                "agent": "h/web-surfer-flash",
                "messages": [{"type": "user_message", "message": "search"}],
            },
        }
        events = [
            {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
                "tool_name": "navigate", "args": {"url": "https://example.com"}, "id": "n"
            }, "result": {}}}
        ]

        trajectory = trajectory_from_session(
            session,
            events,
            task="lookup",
            inputs={"query": "example"},
            preconditions={"start_url": "https://example.com"},
        )

        self.assertEqual(trajectory.id, "h-11111111-2222-3333-4444-555555555555")
        self.assertEqual(trajectory.app, "hcompany-computer")
        self.assertEqual(trajectory.variant, "h-web-surfer-flash")
        self.assertEqual(trajectory.inputs, {"query": "example"})
        self.assertEqual(trajectory.steps[0].kind, "navigate")
        self.assertEqual(trajectory.expected, {})

    def test_answer_and_message_extraction(self):
        self.assertEqual(message_text("hello"), "hello")
        self.assertEqual(message_text([{"message": "a"}, {"message": "b"}]), "a\nb")
        events = [
            {"type": "AgentEvent", "data": {"kind": "answer_event", "answer": {"x": 1}}}
        ]
        self.assertEqual(answer_from_events(events), {"x": 1})

    def test_h_skill_spec_requires_verified_and_embeds_procedure(self):
        skill = Skill(
            id="enter-sum-abc",
            name="Enter sum",
            app="minicalc",
            task="enter_sum",
            variant="current",
            description="Enter a verified spreadsheet sum.",
            parameters={"cell": "B3"},
            preconditions={"saved": False},
            steps=[Action("save", {})],
            expected={"saved": True},
            source_trace_ids=["a", "b"],
            verified=True,
            pass_rate=1.0,
        )

        spec = h_skill_spec(skill)

        self.assertEqual(spec["name"], "skillforge-enter-sum-abc")
        self.assertIn("canonical procedure contract", spec["body"])
        self.assertIn('"verification_pass_rate": 1.0', spec["body"])
        with self.assertRaisesRegex(ValueError, "only verified"):
            h_skill_spec(skill.__class__.from_dict({**skill.to_dict(), "verified": False}))

    def test_live_view_url_prefers_platform_url(self):
        self.assertEqual(
            live_view_url({"id": "abc", "agent_view_url": "https://platform.example/run"}, "eu"),
            "https://platform.example/run",
        )
        self.assertEqual(
            live_view_url({"id": "abc"}, "eu"),
            "https://platform.eu.hcompany.ai/agents/sessions/abc",
        )


if __name__ == "__main__":
    unittest.main()

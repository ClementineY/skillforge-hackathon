import unittest

from skillforge.hcompany import actions_from_events
from skillforge.hverify import (
    HVerificationCase,
    action_sequence_mismatch,
    answer_schema,
    build_execution_payload,
    rendered_skill_steps,
    subset_mismatch,
    verify_case,
)
from skillforge.models import Action, Skill


def skill():
    return Skill(
        id="wiki",
        name="Wikipedia Search Title",
        app="hcompany-web",
        task="wikipedia_search_title",
        variant="h-web-surfer-flash",
        description="Search Wikipedia.",
        parameters={"query": {"required": True, "type": "string"}},
        preconditions={"start_url": "https://www.wikipedia.org/"},
        steps=[Action("write", {
            "element": "wikipedia search",
            "enter": True,
            "overwrite": True,
            "text": "{{query}}",
        })],
        expected={},
        source_trace_ids=["a", "b"],
    )


class StubClient:
    def __init__(self, session, events):
        self.session = session
        self.events = events
        self.payloads = []

    def create_session(self, payload, workflow_type=None, capture_end_state=False):
        self.payloads.append(payload)
        return {"id": "session-verify", "status": {"status": "pending"}}

    def wait_for_session(self, session_id, timeout_s=240, poll_s=3):
        return self.session

    def list_events(self, session_id):
        return self.events


def success_events():
    return [
        {"type": "AgentEvent", "data": {"kind": "tool_result", "tool_req": {
            "tool_name": "write",
            "args": {
                "element": "Wikipedia search input box",
                "enter": True,
                "overwrite": True,
                "text": "Rust programming language",
                "x": 0.47,
                "y": 0.41,
            },
            "id": "one",
        }, "result": {}}}
    ]


class HVerifyTests(unittest.TestCase):
    def test_rendered_steps_substitute_params(self):
        steps = rendered_skill_steps(skill(), {"query": "Linux kernel"})
        self.assertEqual(steps[0]["args"]["text"], "Linux kernel")

    def test_execution_payload_embeds_start_url_schema_and_exact_contract(self):
        case = HVerificationCase(
            "case-rust",
            {"query": "Rust programming language"},
            {"title": "Rust (programming language)"},
        )
        payload = build_execution_payload(skill(), case)
        agent = payload["agent"]
        self.assertEqual(agent["environments"][0]["start_url"], "https://www.wikipedia.org/")
        self.assertEqual(agent["answer_format"]["properties"]["title"], {"type": "string"})
        self.assertIn("procedure contract exactly", payload["messages"])
        self.assertIn("Rust programming language", payload["messages"])

    def test_subset_mismatch_checks_nested_answer(self):
        self.assertIsNone(subset_mismatch({"a": {"b": 1}, "c": 2}, {"a": {"b": 1}}))
        self.assertIn("a.b", subset_mismatch({"a": {"b": 2}}, {"a": {"b": 1}}))

    def test_action_sequence_mismatch_is_exact_after_h_normalization(self):
        actions = actions_from_events(success_events())
        expected = rendered_skill_steps(skill(), {"query": "Rust programming language"})
        self.assertIsNone(action_sequence_mismatch(actions, expected))

    def test_verify_case_passes_only_when_actions_and_answer_match(self):
        session = {
            "id": "session-verify",
            "status": {"status": "completed", "outcome": "success"},
            "latest_answer": {"title": "Rust (programming language)"},
        }
        client = StubClient(session, success_events())
        case = HVerificationCase(
            "case-rust",
            {"query": "Rust programming language"},
            {"title": "Rust (programming language)"},
        )

        result = verify_case(client, skill(), case)

        self.assertTrue(result["passed"])
        self.assertEqual(result["failure_reasons"], [])
        self.assertEqual(result["actions"][0]["kind"], "write")

    def test_verify_case_rejects_answer_or_action_mismatch(self):
        session = {
            "id": "session-verify",
            "status": {"status": "completed", "outcome": "success"},
            "latest_answer": {"title": "Wrong"},
        }
        client = StubClient(session, success_events())
        case = HVerificationCase(
            "case-rust",
            {"query": "Rust programming language"},
            {"title": "Rust (programming language)"},
        )
        result = verify_case(client, skill(), case)
        self.assertFalse(result["passed"])
        self.assertTrue(any("answer.title" in reason for reason in result["failure_reasons"]))


if __name__ == "__main__":
    unittest.main()

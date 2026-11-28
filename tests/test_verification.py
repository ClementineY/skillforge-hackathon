import copy
import unittest

from skillforge.models import Action, Skill, VerificationCase
from skillforge.sandbox import MiniCalcSandbox, SandboxActionError
from skillforge.verify import behavior_key, verify_library, verify_skill


def make_skill(steps=None, expected=None, task="sum-column"):
    return Skill(
        id="skill.sum-column",
        name="Sum a column",
        app="libreoffice-calc",
        task=task,
        variant="default",
        description="Put a SUM formula in a requested result cell.",
        parameters={
            "target_cell": {"type": "cell", "examples": ["A3", "B4"]},
            "start_cell": {"type": "cell", "examples": ["A1", "B1"]},
            "end_cell": {"type": "cell", "examples": ["A2", "B3"]},
        },
        preconditions={"cells": {"{{start_cell}}": {}}},
        steps=steps
        or [
            Action("select_cell", {"cell": "{{target_cell}}"}),
            Action(
                "enter_formula",
                {"expression": "=SUM({{start_cell}}:{{end_cell}})"},
            ),
            Action("save", {}),
        ],
        expected=expected or {"saved": True},
        source_trace_ids=["trace-1", "trace-2"],
    )


def make_case(expected=None, params=None, task="sum-column"):
    return VerificationCase(
        id="case-a",
        app="libreoffice-calc",
        task=task,
        params=params
        or {
            "target_cell": "A3",
            "start_cell": "A1",
            "end_cell": "A2",
        },
        initial_state={"cells": {"A1": 2, "A2": 3}},
        expected=expected
        or {
            "cells": {
                "A3": {"value": 5, "formula": "=SUM(A1:A2)"},
            },
            "saved": True,
        },
    )


class MiniCalcSandboxTests(unittest.TestCase):
    def test_executes_supported_actions_and_returns_copies(self):
        sandbox = MiniCalcSandbox({"cells": {"A1": 2, "A2": 3}})
        sandbox.execute(Action("select_cell", {"cell": "A3"}))
        sandbox.execute(Action("enter_formula", {"expression": "=A1+A2"}))
        sandbox.execute(Action("format_cell", {"cell": "A3", "style": "currency"}))
        sandbox.execute(Action("save"))

        state = sandbox.snapshot()
        self.assertEqual(5, state["cells"]["A3"]["value"])
        self.assertEqual("currency", state["cells"]["A3"]["format"])
        self.assertTrue(state["saved"])
        state["cells"]["A3"]["value"] = 999
        self.assertEqual(5, sandbox.snapshot()["cells"]["A3"]["value"])

    def test_rejects_unsafe_or_malformed_actions(self):
        sandbox = MiniCalcSandbox()
        with self.assertRaisesRegex(SandboxActionError, "selected cell"):
            sandbox.execute(Action("type_text", {"text": "2"}))
        sandbox.execute(Action("select_cell", {"cell": "A1"}))
        with self.assertRaisesRegex(SandboxActionError, "unsupported formula"):
            sandbox.execute(Action("enter_formula", {"expression": "=1*2"}))
        with self.assertRaisesRegex(SandboxActionError, "unknown action"):
            sandbox.execute(Action("click_everything", {}))

    def test_boolean_state_never_matches_a_number(self):
        sandbox = MiniCalcSandbox({"saved": True, "cells": {"A1": True}})
        self.assertFalse(sandbox.matches({"saved": 1})[0])
        self.assertFalse(sandbox.matches({"cells": {"A1": 1}})[0])
        with self.assertRaisesRegex(ValueError, "saved must be a boolean"):
            MiniCalcSandbox({"saved": "false"})


class VerificationTests(unittest.TestCase):
    def test_successful_parameterized_replay_records_every_step(self):
        result = verify_skill(make_skill(), [make_case()])

        self.assertTrue(result.verified)
        self.assertEqual(1, result.passed)
        self.assertEqual(1, result.total)
        case = result.case_results[0]
        self.assertTrue(case["passed"])
        self.assertEqual(3, len(case["step_evidence"]))
        self.assertTrue(all(step["success"] for step in case["step_evidence"]))
        self.assertEqual(5, case["final_state"]["cells"]["A3"]["value"])

    def test_action_failure_includes_step_error_and_state(self):
        broken = make_skill(
            steps=[
                Action("select_cell", {"cell": "{{target_cell}}"}),
                Action("enter_formula", {"expression": "=A1*A2"}),
            ]
        )
        result = verify_skill(broken, [make_case()])

        self.assertFalse(result.verified)
        self.assertEqual(0, result.passed)
        case = result.case_results[0]
        self.assertIn("unsupported formula", case["failure_reason"])
        self.assertFalse(case["step_evidence"][-1]["success"])
        self.assertEqual("A3", case["final_state"]["selected"])

    def test_end_state_failure_is_distinct_from_step_failure(self):
        case = make_case(expected={"cells": {"A3": {"value": 99}}})
        result = verify_skill(make_skill(), [case])

        self.assertFalse(result.verified)
        record = result.case_results[0]
        self.assertIn("end-state mismatch", record["failure_reason"])
        self.assertEqual(3, len(record["step_evidence"]))
        self.assertTrue(all(step["success"] for step in record["step_evidence"]))

    def test_missing_parameter_is_reported_as_binding_failure(self):
        case = make_case(
            params={"target_cell": "A3", "start_cell": "A1"},
            expected={"saved": True},
        )
        result = verify_skill(make_skill(), [case])

        self.assertFalse(result.verified)
        self.assertIn("invalid verification contract", result.case_results[0]["failure_reason"])
        self.assertIn("end_cell", result.case_results[0]["failure_reason"])

    def test_rejects_vacuous_skills_and_oracles(self):
        no_steps = make_skill()
        no_steps.steps = []
        self.assertIn(
            "at least one action",
            verify_skill(no_steps, [make_case()]).case_results[0]["failure_reason"],
        )

        no_declared_end = make_skill()
        no_declared_end.expected = {}
        self.assertIn(
            "skill expected state",
            verify_skill(no_declared_end, [make_case()]).case_results[0]["failure_reason"],
        )

        empty_oracle = make_case()
        empty_oracle.expected = {}
        self.assertIn(
            "independent expected state",
            verify_skill(make_skill(), [empty_oracle]).case_results[0]["failure_reason"],
        )

    def test_validates_parameter_types_and_declared_end_state(self):
        wrong_type = make_case()
        wrong_type.params["target_cell"] = 3
        self.assertIn(
            "must have type cell",
            verify_skill(make_skill(), [wrong_type]).case_results[0]["failure_reason"],
        )

        inconsistent = make_skill(expected={"saved": False})
        result = verify_skill(inconsistent, [make_case()])
        self.assertFalse(result.verified)
        self.assertIn("declared end-state mismatch", result.case_results[0]["failure_reason"])

    def test_rejects_unasserted_cell_side_effects(self):
        skill = make_skill()
        skill.steps = [
            Action("select_cell", {"cell": "Z99"}),
            Action("type_text", {"text": 999}),
        ] + skill.steps
        result = verify_skill(skill, [make_case()])

        self.assertFalse(result.verified)
        self.assertIn("unasserted cell side effect", result.case_results[0]["failure_reason"])
        self.assertIn("Z99", result.case_results[0]["failure_reason"])

    def test_verification_does_not_mutate_inputs(self):
        skill = make_skill()
        case = make_case()
        before_skill = copy.deepcopy(skill)
        before_case = copy.deepcopy(case)

        verify_skill(skill, [case])

        self.assertEqual(before_skill, skill)
        self.assertEqual(before_case, case)
        self.assertFalse(skill.verified)
        self.assertEqual(0.0, skill.pass_rate)

    def test_library_filters_cases_updates_copies_and_requires_all_to_pass(self):
        skill = make_skill()
        other_task_case = make_case(task="format-budget")
        passed = make_case()
        failed = make_case(expected={"cells": {"A3": {"value": 8}}})

        updated, results, verified = verify_library(
            [skill], [other_task_case, passed, failed]
        )

        self.assertIsNot(skill, updated[0])
        self.assertFalse(skill.verified)
        self.assertFalse(updated[0].verified)
        self.assertEqual(0.5, updated[0].pass_rate)
        self.assertEqual(2, results[0].total)
        self.assertEqual([], verified)

    def test_behavioral_dedup_ignores_variant_but_not_task(self):
        first = make_skill()
        first.id = "skill-current"
        first.variant = "current"
        first.fingerprint = "version-specific-a"
        second = copy.deepcopy(first)
        second.id = "skill-legacy-copy"
        second.name = "Same behavior, different label"
        second.variant = "legacy"
        second.fingerprint = "version-specific-b"
        second.source_trace_ids = ["trace-3", "trace-4", "trace-5"]

        self.assertEqual(behavior_key(first), behavior_key(second))
        other_task = copy.deepcopy(second)
        other_task.task = "another-task"
        self.assertNotEqual(behavior_key(first), behavior_key(other_task))

        updated, results, published = verify_library([first, second], [make_case()])
        self.assertTrue(all(skill.verified for skill in updated))
        self.assertTrue(all(result.verified for result in results))
        self.assertEqual(1, len(published))
        self.assertEqual(
            ["trace-1", "trace-2", "trace-3", "trace-4", "trace-5"],
            published[0].source_trace_ids,
        )

    def test_library_honors_skill_and_variant_case_selectors(self):
        current = make_skill()
        current.id = "current"
        current.name = "Current"
        current.variant = "current"
        legacy = make_skill()
        legacy.id = "legacy"
        legacy.name = "Legacy"
        legacy.variant = "legacy"
        targeted = make_case()
        targeted.skill_id = "current"
        targeted.skill_name = "Current"
        targeted.variant = "current"

        updated, results, verified = verify_library([current, legacy], [targeted])

        self.assertTrue(updated[0].verified)
        self.assertFalse(updated[1].verified)
        self.assertEqual(1, results[0].total)
        self.assertEqual(0, results[1].total)
        self.assertEqual(["current"], [skill.id for skill in verified])


if __name__ == "__main__":
    unittest.main()

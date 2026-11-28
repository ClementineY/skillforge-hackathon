import unittest

from skillforge.evaluate import CONDITIONS, evaluate
from skillforge.models import Action, EvaluationTask, Skill, Trajectory


def _steps(first, second, result, first_value, second_value, *, legacy=False):
    formula_action = (
        Action("type_text", {"text": "SUM({}:{})".format(first, second)})
        if legacy
        else Action(
            "enter_formula", {"expression": "=SUM({}:{})".format(first, second)}
        )
    )
    return [
        Action("select_cell", {"cell": first}),
        Action("type_text", {"text": first_value}),
        Action("select_cell", {"cell": second}),
        Action("type_text", {"text": second_value}),
        Action("select_cell", {"cell": result}),
        formula_action,
        Action("format_cell", {"cell": result, "style": "currency"}),
        Action("save", {}),
    ]


def _templated_steps(*, legacy=False):
    formula_action = (
        Action("type_text", {"text": "SUM({{source_range}})"})
        if legacy
        else Action(
            "enter_formula", {"expression": "=SUM({{source_range}})"}
        )
    )
    return [
        Action("select_cell", {"cell": "{{first_cell}}"}),
        Action("type_text", {"text": "{{first_value}}"}),
        Action("select_cell", {"cell": "{{second_cell}}"}),
        Action("type_text", {"text": "{{second_value}}"}),
        Action("select_cell", {"cell": "{{result_cell}}"}),
        formula_action,
        Action(
            "format_cell",
            {"cell": "{{result_cell}}", "style": "currency"},
        ),
        Action("save", {}),
    ]


class EvaluateTests(unittest.TestCase):
    def test_all_conditions_use_deterministic_retrieval_and_ground_truth(self):
        task = EvaluationTask(
            id="heldout-1",
            app="minicalc",
            task="enter_sum",
            description="Sum two held-out values.",
            params={
                "first_cell": "F1",
                "second_cell": "F2",
                "result_cell": "F3",
                "first_value": "2",
                "second_value": "3",
                "source_range": "F1:F2",
            },
            initial_state={"cells": {}, "selected": None, "saved": False},
            expected={
                "cells": {
                    "F1": {"value": 2},
                    "F2": {"value": 3},
                    "F3": {"value": 5, "format": "currency"},
                },
                "saved": True,
            },
        )

        # The lexical retrieval rule chooses z-literal-wrong, proving raw
        # trajectories do not receive task parameter binding.
        raw_good = Trajectory(
            id="a-literal-good",
            app="minicalc",
            task="enter_sum",
            variant="current",
            description="",
            inputs={},
            preconditions={"saved": False},
            steps=_steps("F1", "F2", "F3", "2", "3"),
            expected={},
        )
        raw_wrong = Trajectory(
            id="z-literal-wrong",
            app="minicalc",
            task="enter_sum",
            variant="current",
            description="",
            inputs={},
            preconditions={"saved": False},
            steps=_steps("A1", "A2", "A3", "10", "20"),
            expected={},
        )

        # Higher provenance ranks first for the unverified condition, but its
        # legacy formula entry is broken. Verification filtering removes it.
        broken = Skill(
            id="a-legacy",
            name="Legacy sum",
            app="minicalc",
            task="enter_sum",
            variant="legacy",
            description="",
            parameters={},
            preconditions={"saved": False},
            steps=_templated_steps(legacy=True),
            expected={},
            source_trace_ids=["legacy-1", "legacy-2", "legacy-3"],
            verified=False,
        )
        verified = Skill(
            id="z-current",
            name="Current sum",
            app="minicalc",
            task="enter_sum",
            variant="current",
            description="",
            parameters={},
            preconditions={"saved": False},
            steps=_templated_steps(),
            # Deliberately false candidate metadata: scoring must use the
            # held-out task expected state, not this declaration.
            expected={"cells": {"Z99": {"value": -1}}},
            source_trace_ids=["current-1", "current-2"],
            verified=True,
            pass_rate=1.0,
        )

        report = evaluate(
            [raw_good, raw_wrong], [verified, broken], [task]
        )

        self.assertEqual(tuple(report["conditions"]), CONDITIONS)
        self.assertEqual(
            report["metadata"]["label"], "deterministic_smoke_benchmark"
        )
        expected_rates = {
            "no_library": 0.0,
            "raw_trajectory": 0.0,
            "unverified_skill": 0.0,
            "verified_skill": 1.0,
        }
        for name, expected_rate in expected_rates.items():
            condition = report["conditions"][name]
            self.assertEqual(condition["attempts"], 1)
            self.assertEqual(condition["success_rate"], expected_rate)

        self.assertEqual(
            report["conditions"]["raw_trajectory"]["cases"][0]["plan_id"],
            "z-literal-wrong",
        )
        self.assertEqual(
            report["conditions"]["unverified_skill"]["cases"][0]["plan_id"],
            "a-legacy",
        )
        self.assertEqual(
            report["conditions"]["verified_skill"]["cases"][0]["plan_id"],
            "z-current",
        )
        self.assertTrue(
            report["conditions"]["verified_skill"]["cases"][0]["success"]
        )


if __name__ == "__main__":
    unittest.main()

import json
import unittest

from skillforge.induce import induce_skills
from skillforge.models import (
    Action,
    Skill,
    StepEvidence,
    Trajectory,
    VerificationCase,
    VerificationResult,
    render_template,
)


def trace(trace_id, source, target, total):
    return Trajectory(
        id=trace_id,
        app="minicalc",
        task="sum_column",
        variant="formula",
        description="Sum a column into a target cell",
        inputs={"source": source, "target": target, "total": total},
        preconditions={"range_exists": source},
        steps=[
            Action("select", {"cell": target}),
            Action("type", {"text": "=SUM(%s)" % source}),
            Action("press", {"key": "ENTER"}),
        ],
        expected={"cells": {target: total}, "selected": target},
    )


class RenderTemplateTests(unittest.TestCase):
    def test_exact_reference_preserves_type_and_embedded_reference_is_text(self):
        value = {
            "count": "{{count}}",
            "formula": "=SUM({{range}})",
            "cell_{{column}}": "ready",
        }
        rendered = render_template(value, {"count": 3, "range": "A1:A3", "column": "B"})
        self.assertEqual(rendered, {"count": 3, "formula": "=SUM(A1:A3)", "cell_B": "ready"})
        self.assertEqual(render_template("{{count}}\n", {"count": 3}), "3\n")

    def test_missing_parameter_and_key_collision_are_explicit(self):
        with self.assertRaisesRegex(KeyError, "missing template parameter"):
            render_template("{{missing}}", {})
        with self.assertRaisesRegex(ValueError, "duplicate mapping key"):
            render_template({"{{left}}": 1, "{{right}}": 2}, {"left": "A", "right": "A"})


class InductionTests(unittest.TestCase):
    def test_induces_typed_and_embedded_parameters(self):
        skill = induce_skills(
            [trace("trace-b", "C1:C2", "D1", 9), trace("trace-a", "A1:A3", "B1", 6)]
        )[0]

        self.assertEqual(skill.source_trace_ids, ["trace-a", "trace-b"])
        self.assertEqual(set(skill.parameters), {"source", "target", "total"})
        self.assertEqual(skill.steps[0].args, {"cell": "{{target}}"})
        self.assertEqual(skill.steps[1].args, {"text": "=SUM({{source}})"})
        self.assertEqual(skill.expected, {"cells": {"{{target}}": "{{total}}"}, "selected": "{{target}}"})
        rendered = render_template(skill.expected, {"target": "F2", "total": 42})
        self.assertEqual(rendered, {"cells": {"F2": 42}, "selected": "F2"})

    def test_id_and_fingerprint_do_not_depend_on_input_order(self):
        first = induce_skills([trace("b", "C1:C2", "D1", 9), trace("a", "A1:A3", "B1", 6)])[0]
        second = induce_skills([trace("a", "A1:A3", "B1", 6), trace("b", "C1:C2", "D1", 9)])[0]
        self.assertEqual(first.id, second.id)
        self.assertEqual(first.fingerprint, second.fingerprint)

    def test_singletons_are_skipped_and_groups_are_separate(self):
        singleton = trace("only", "A1:A2", "B1", 3)
        singleton.task = "other_task"
        skills = induce_skills([singleton, trace("a", "A1:A3", "B1", 6), trace("b", "C1:C2", "D1", 9)])
        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0].task, "sum_column")

    def test_divergent_actions_report_group_and_step(self):
        left = trace("left", "A1:A3", "B1", 6)
        right = trace("right", "C1:C2", "D1", 9)
        right.steps[1] = Action("click", {"cell": "D1"})
        with self.assertRaisesRegex(ValueError, r"action kinds diverge at steps\[1\]"):
            induce_skills([left, right])

    def test_unexplained_value_divergence_reports_path_and_ids(self):
        left = trace("left", "A1:A3", "B1", 6)
        right = trace("right", "C1:C2", "D1", 9)
        left.steps[2].args["key"] = "RETURN"
        with self.assertRaisesRegex(ValueError, r"steps\[2\]\.args\.key.*left=.*right="):
            induce_skills([left, right])

    def test_equal_values_keep_distinct_parameter_positions(self):
        def pair(trace_id, left, right):
            return Trajectory(
                id=trace_id,
                app="minicalc",
                task="join_pair",
                variant="text",
                description="Join two labels",
                inputs={"left": left, "right": right},
                preconditions={"ready": True},
                steps=[Action("type", {"text": "%s+%s" % (left, right)})],
                expected={"text": "%s+%s" % (left, right)},
            )

        skill = induce_skills([pair("a", "A", "A"), pair("b", "B", "C")])[0]

        self.assertEqual(skill.steps[0].args["text"], "{{left}}+{{right}}")
        self.assertEqual(skill.expected["text"], "{{left}}+{{right}}")
        self.assertEqual(set(skill.parameters), {"left", "right"})
        self.assertEqual(
            render_template(skill.steps[0].args["text"], {"left": "X", "right": "Y"}),
            "X+Y",
        )

    def test_overlapping_values_prefer_the_longest_positional_parameter(self):
        def formula(trace_id, cell, source_range):
            return Trajectory(
                id=trace_id,
                app="minicalc",
                task="annotate_sum",
                variant="formula",
                description="Write a range formula and its first cell",
                inputs={"cell": cell, "source_range": source_range},
                preconditions={},
                steps=[
                    Action(
                        "type",
                        {"text": "=SUM(%s)@%s" % (source_range, cell)},
                    )
                ],
                expected={"saved": True},
            )

        skill = induce_skills(
            [
                formula("a", "A1", "A1:A10"),
                formula("b", "B2", "B2:B20"),
            ]
        )[0]

        template = skill.steps[0].args["text"]
        self.assertEqual(template, "=SUM({{source_range}})@{{cell}}")
        self.assertEqual(
            render_template(
                template, {"cell": "C4", "source_range": "C4:C99"}
            ),
            "=SUM(C4:C99)@C4",
        )

    def test_equal_values_are_disambiguated_in_mapping_keys(self):
        def mapped(trace_id, left, right, reverse_order=False):
            entries = [
                ("%s+%s" % (left, right), "joined"),
                ("status", "ready"),
            ]
            if reverse_order:
                entries.reverse()
            return Trajectory(
                id=trace_id,
                app="minicalc",
                task="label_map",
                variant="text",
                description="Store a joined label as a state key",
                inputs={"left": left, "right": right},
                preconditions={},
                steps=[Action("save", {})],
                expected={"labels": dict(entries)},
            )

        first = mapped("a", "A", "A")
        second = mapped("b", "B", "C", reverse_order=True)
        skill = induce_skills([second, first])[0]

        self.assertEqual(
            skill.expected,
            {
                "labels": {
                    "{{left}}+{{right}}": "joined",
                    "status": "ready",
                }
            },
        )
        self.assertEqual(
            render_template(skill.expected, {"left": "M", "right": "N"}),
            {"labels": {"M+N": "joined", "status": "ready"}},
        )

    def test_models_round_trip_through_json(self):
        original = induce_skills([trace("a", "A1:A3", "B1", 6), trace("b", "C1:C2", "D1", 9)])[0]
        payload = json.loads(json.dumps(original.to_dict()))
        restored = Skill.from_dict(payload)
        self.assertEqual(restored.to_dict(), original.to_dict())

    def test_verification_case_selectors_round_trip_and_remain_optional(self):
        selected = VerificationCase.from_dict(
            {
                "id": "case-1",
                "app": "minicalc",
                "task": "sum_column",
                "params": {},
                "initial_state": {},
                "expected": {},
                "skill_id": "sum-column-123",
                "skill_name": "Sum Column",
                "variant": "current",
            }
        )
        self.assertEqual(selected.skill_id, "sum-column-123")
        self.assertEqual(selected.skill_name, "Sum Column")
        self.assertEqual(selected.variant, "current")
        self.assertEqual(VerificationCase.from_dict(selected.to_dict()), selected)

        legacy = selected.to_dict()
        for name in ("skill_id", "skill_name", "variant"):
            legacy.pop(name)
        restored = VerificationCase.from_dict(legacy)
        self.assertIsNone(restored.skill_id)
        self.assertNotIn("skill_id", restored.to_dict())

    def test_artifact_boolean_fields_require_json_booleans(self):
        skill_payload = induce_skills(
            [trace("a", "A1:A3", "B1", 6), trace("b", "C1:C2", "D1", 9)]
        )[0].to_dict()
        skill_payload["verified"] = "false"
        with self.assertRaisesRegex(ValueError, "skill.verified must be a boolean"):
            Skill.from_dict(skill_payload)

        evidence_payload = StepEvidence(0, Action("save"), False).to_dict()
        evidence_payload["success"] = 0
        with self.assertRaisesRegex(ValueError, "step_evidence.success must be a boolean"):
            StepEvidence.from_dict(evidence_payload)

        result_payload = VerificationResult("skill-1", False, 0, 1, [{}]).to_dict()
        result_payload["verified"] = "false"
        with self.assertRaisesRegex(ValueError, "verification_result.verified must be a boolean"):
            VerificationResult.from_dict(result_payload)


if __name__ == "__main__":
    unittest.main()

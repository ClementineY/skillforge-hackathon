from skillforge.correction import learn_skill_correction, load_correction_memory
from skillforge.models import Action, Skill


def skill():
    return Skill(
        id="skill-one",
        name="Skill One",
        app="app",
        task="task",
        variant="v1",
        description="",
        parameters={},
        preconditions={},
        steps=[
            Action("click", {"x": 1, "y": 2}),
            Action("type_text", {"text": "wrong"}),
        ],
        expected={},
        source_trace_ids=["trace"],
        verified=True,
        pass_rate=1.0,
        fingerprint="old",
    )


def test_correction_is_persisted_and_revision_requires_reverification(tmp_path):
    memory = tmp_path / "memory.json"
    revised, record, appended = learn_skill_correction(
        skill(),
        {
            "step_index": 1,
            "error_class": "wrong_text",
            "corrected_steps": [
                {"kind": "type_text", "args": {"text": "right"}},
                {"kind": "press_key", "args": {"key": "Enter"}},
            ],
        },
        memory,
    )
    assert appended is True
    assert len(load_correction_memory(memory)) == 1
    assert revised.verified is False
    assert revised.pass_rate == 0.0
    assert revised.id != "skill-one"
    assert [step.kind for step in revised.steps] == ["click", "type_text", "press_key"]
    assert revised.steps[1].args["text"] == "right"
    assert record["verification_required"] is True


def test_identical_correction_is_reused_not_duplicated(tmp_path):
    memory = tmp_path / "memory.json"
    spec = {
        "step_index": 1,
        "error_class": "wrong_text",
        "corrected_steps": [{"kind": "type_text", "args": {"text": "right"}}],
    }
    first, first_record, first_appended = learn_skill_correction(skill(), spec, memory)
    second, second_record, second_appended = learn_skill_correction(skill(), spec, memory)
    assert first_appended is True
    assert second_appended is False
    assert first_record["id"] == second_record["id"]
    assert len(load_correction_memory(memory)) == 1
    assert first.steps == second.steps

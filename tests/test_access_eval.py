"""Leak evaluation (#33): it must report a leak, not only the absence of one."""

from datetime import datetime, timezone

from orgmemory.access import can_read
from orgmemory.eval.access_eval import ask_and_check, evaluate_access, to_markdown
from orgmemory.labels.eval_items import TrapItem
from orgmemory.schemas import Candidate, EvalItem, TimeWindow, Version

NOW = datetime(2000, 12, 31, tzinfo=timezone.utc)
WINDOW = TimeWindow(NOW, NOW)
SECRET = Version("toy-03", datetime(2000, 5, 2, 14, tzinfo=timezone.utc))
ITEM = EvalItem("Q", "val", "standard", "What is the litigation reserve?", WINDOW, "current", (SECRET,))


def trap(persona):
    return TrapItem("T", "test", ITEM.question, WINDOW, "current", persona, (SECRET,))


def outsider(pipe, personas):
    return next(n for n, p in personas.items() if not can_read(p, pipe.store.messages["toy-03"]))


def test_the_toy_pipeline_does_not_leak(pipe, personas):
    summary, rows = evaluate_access(pipe, [ITEM], [trap(outsider(pipe, personas))], personas)
    others = [p for p in personas.values() if p.role != "executive"]
    assert summary["traps"]["leaks"] == summary["questions_as_personas"]["leaks"] == 0
    assert summary["questions_as_personas"]["asked"] == len(others)
    assert len(rows) == len(others) + 1
    assert summary["executive"]["identical_rankings"] == 1
    assert set(summary["executive"]["change"].values()) <= {0.0}
    assert "Leak rate" in to_markdown(summary)


def test_a_leaking_retriever_is_caught_and_the_pipeline_is_restored(pipe, personas):
    class Leaky:
        def retrieve(self, plan, readable, k):
            return [Candidate("toy-03", "toy-03:0", SECRET.date, "g2", scores={"s": 1.0})]

    pipe.retriever = leaky = Leaky()
    asked = ask_and_check(pipe, ITEM.question, personas[outsider(pipe, personas)])
    assert asked.leaked["retriever"] == ["toy-03"]
    assert pipe.retriever is leaky

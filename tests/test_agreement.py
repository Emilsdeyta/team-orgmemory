import pytest

from orgmemory.eval.agreement import cohen_kappa, read_sheet

SHEET = """# Hand check

## 1. rule: quote

- [x] yes  - [ ] no  - [ ] can't tell

## 2. rule: subject

- [ ] yes  - [ ] no  - [X] can't tell

## 3. rule: subject

- [ ] yes  - [ ] no  - [ ] can't tell

## 4. rank 7

- announces a change: [ ] yes [x] no
- a hint is the earlier version: [x] yes [ ] no
"""


def test_read_sheet_reads_ticks_and_skips_unticked_items():
    assert read_sheet(SHEET) == {1: "yes", 2: "can't tell", 4: "no"}
    assert read_sheet(SHEET, "a hint is the earlier version") == {4: "yes"}


def test_cohen_kappa():
    # 2x2 table [[20, 5], [10, 15]]: observed 0.70, expected 0.50 -> kappa 0.40
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(["yes"] * 5, ["yes"] * 5) == 1.0

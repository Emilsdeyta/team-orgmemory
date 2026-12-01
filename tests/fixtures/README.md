# Test fixtures

Hand-written records used only to test code paths: pipeline wiring, access rules, the API. They are
never used for training or evaluation, and they describe a made-up organisation (`org.test`).

`toy_org.jsonl` — seven items of a toy company with three departments, in the `Store` JSONL format:

| doc | Department | Visibility | Readable by |
|---|---|---|---|
| toy-01, toy-02 | finance | private | participants (anna, mark, ceo), finance head, executive |
| toy-03 | legal | private | lena, ceo, legal head, executive |
| toy-04 | trading | private | tom, trading head, executive |
| toy-05 | — | company | everyone |
| toy-06 | finance | department | finance members and head, executive |
| toy-07 | — | (missing → private) | executive only: default deny |

The personas that go with it are in `configs/dev.yaml`.

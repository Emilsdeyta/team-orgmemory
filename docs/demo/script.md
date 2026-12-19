# Demo video script

**Recording status: Pending**

1. Open `http://localhost:8000/` and log in with a team-provided demo account.
2. Ask: “What is the litigation reserve?” This question is used in the README quickstart.
3. Click a citation in the answer. Inspect the source card’s subject, date, sender, and excerpt.
   Expand the excerpt if it is shortened.
4. Log out, sign in with another demo account, and ask the same question. Compare the answer and
   citations available to each account; do not assume the results will differ.
5. Ask: “What time is it?” The API does not treat this as a greeting or thank-you; it sends the
   question through the normal question pipeline. Do not present it as a clock lookup.
6. Ask: “What capital budget did Enron approve in 2001 for constructing an offshore wind and
   hydrogen terminal in Reykjavik, Iceland?” This is documented as `absent_topic` in
   [questions/test.jsonl](../../questions/test.jsonl). Show the actual result; do not promise that
   the system will refuse or invent an answer.

## Questions for the team

- Which demo accounts and personas should be used for the access comparison?

## Sources

- The company question: [README.md](../../README.md).
- The citation, login, and logout behavior: [LoginView.tsx](../../ui/src/components/LoginView.tsx),
  [App.tsx](../../ui/src/App.tsx), and [Evidence.tsx](../../ui/src/components/Evidence.tsx).
- Question handling: [api.py](../../src/orgmemory/app/api.py) and
  [smalltalk.py](../../src/orgmemory/app/smalltalk.py).
- The `absent_topic` label: [questions/test.jsonl](../../questions/test.jsonl).

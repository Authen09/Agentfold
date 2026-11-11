# AGENTS.md

Read `PROJECT.md` first, then run `git log --oneline -10`.

## Rules
- Work on ONE phase at a time. Say which phase and which acceptance test you are working on.
- Write tests first, then code. Run the tests and show the actual output before claiming success.
- Never edit, skip, or delete a test just to make it pass. If a test looks wrong, stop and ask.
- Do not change the IR in `agentfold/ir.py` or the scope in `PROJECT.md` without asking.
- All LLM calls go through `agentfold.llm.client` (budgeted and logged). No direct provider SDK calls elsewhere.
- Tests use `FakeLLM`. Real-API tests are marked `@pytest.mark.live` and only run with `--live`.
- Write only inside this project folder. Do not install anything globally; use the project virtualenv.
- Never print, log, or commit API keys. Read them from environment variables.
- Commit after each passing phase with a clear message.

## At the end of every session
Summarize: what changed, what is untested, and any assumptions you made.

# Releasing agentfold 0.3.0

Everything is prepared in the repo; these are the steps only the owner can do, in
order. Each step says how to check it worked.

## 0. Push and get CI green
```bash
git push origin main
```
Check https://github.com/Authen09/Agentfold/actions: `test` (3.11–3.13),
`mcp-windows` and `space` must all pass.

## 1. PyPI (Trusted Publishing)
1. On PyPI, open the `agentfold` project → **Publishing** → add a trusted publisher:
   owner `Authen09`, repository `Agentfold`, workflow `publish.yml`, environment `pypi`.
2. In GitHub → Settings → Environments, create an environment named `pypi`
   (optionally require your approval before it runs).
3. Tag and push. The tag must match `agentfold/__init__.py` (`0.3.0`):
   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```
4. The **Publish to PyPI** workflow tests, builds and uploads.
   Check: https://pypi.org/project/agentfold/ shows 0.3.0 with the Authen09/Agentfold
   links, and in a fresh venv `pip install agentfold==0.3.0 && agentfold --version`
   prints `agentfold 0.3.0`.
5. Housekeeping: the 0.2.0 and 0.2.1 sdists on PyPI include private notes. Yank
   those releases or delete their files (PyPI → Manage → Releases).

Fallback without Trusted Publishing: `twine upload dist/agentfold-0.3.0*`
(rebuild `dist/` from the tagged commit first).

## 2. Hugging Face Space (after 0.3.0 is on PyPI)
The Space installs `agentfold==0.3.0` from PyPI, so it can't build before step 1.
1. Create a Space: SDK **Gradio**, public, free CPU hardware.
2. Push the three files in `space/` (`app.py`, `README.md`, `requirements.txt`) to
   the Space's repository root.
3. Don't add any secrets: the Space needs none.
4. Check: the Space builds; the four tabs work; the page's MCP note shows its real
   `https://<you>-<space>.hf.space/gradio_api/mcp/` address; an MCP client lists
   `list_examples`, `analyze_example` and `compile_and_run_example`.

## 3. Colab
After step 1 (the tag exists), the notebook's install cell works as committed.
Optional: change its `AGENTFOLD_PIP` to `"agentfold[langgraph]==0.3.0"`. Check: open
https://colab.research.google.com/github/Authen09/Agentfold/blob/main/examples/notebooks/agentfold_quickstart.ipynb
and Run all, with no key.

## 4. Website and README (after steps 1–2, needs a decision)
The site's tests forbid external links until they're confirmed, and forbid
`pip install agentfold` until it's on PyPI. Going live means:
1. In `frontend/site/get-started.html`, turn the two "opens with the 0.3.0 release"
   lines into real buttons, using their `data-release-url` (fill in the Space URL).
2. Replace "Not on PyPI yet" (get-started, docs, index ×2, styleguide) with the
   `pip install agentfold` command.
3. Update the site tests to allow exactly those confirmed links and the PyPI
   install line.
4. README: replace "Link added once the Space is deployed" with the Space URL, and
   drop the "not on PyPI yet" note in **Try it**.

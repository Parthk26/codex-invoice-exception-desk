# Invoice exception desk (OpenAI edition)

A multi-agent system for accounts payable. It takes one supplier invoice and checks it against the purchase
order, the goods received and the company's AP policy. It then decides **pay / hold / escalate**, cites the
evidence, pauses for the AP manager when policy requires it, writes the decision to a mock ERP and, for holds,
drafts the vendor email.

The agents run on **OpenAI GPT models**: an orchestrator on `gpt-6.2-sol` and specialists on `gpt-6-luna`.
A deterministic policy engine checks every finding they make.

- **Code, setup and design:** [code/README.md](code/README.md)
- **Architecture diagram:** [code/docs/architecture.md](code/docs/architecture.md)
- **The use case:** [USE_CASE.md](USE_CASE.md); shared conventions: [COMMON.md](COMMON.md)

## Quick start

```
cd code
python -m venv .venv
.venv\Scripts\activate                   # source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
copy .env.example .env                   # then set OPENAI_API_KEY
python -m app run --case ../samples/UC1-S01.json --out out/UC1-S01.json --auto-approve
python -m app eval --cases tests/cases
pip install -r requirements-ui.txt && python -m app ui   # showcase + approval screen
```

## Data

`data/` (SQLite + CSV), `docs/` (AP policy, vendor agreements, vendor emails), `samples/` and `schema/` are a
synthetic data pack for a fictional company, Kestrel Auto Components Pvt Ltd. All companies, people and figures
are invented.

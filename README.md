# BizPilot \u2014 AI Chief of Staff for Small Business

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UzairKahnx/BizPilot/blob/master/BizPilot.ipynb)

BizPilot reads a small business's sales, inventory, expenses, and customer reviews, then produces a one-page **Owner Brief**: a business health score, the top 3 actions for today, and the money impact of each.

## What it is

A single-notebook (`BizPilot.ipynb`) AI chief of staff built with **CrewAI `Process.hierarchical`**, designed to run in **Google Colab** (or local Jupyter). Every number comes from deterministic pandas tools (never LLM math); agents interpret, prioritise, and communicate.

## Architecture

- **Business Lead** (manager) delegates to five workers and ranks findings by money impact.
- **Workers (\u00b52 tools each):** Sales Analyst, Inventory Analyst, Cash Flow Analyst, Customer Voice Analyst, Market Watcher.
- **Deterministic tools:** days of stock, reorder quantity, true margin, cash runway, complaint themes, price-gap checks, etc.
- **Output:** Owner Brief (health score, top-3 actions with money impact + "Why?" evidence, review notes).
- **Frontend:** Gradio UI with file upload, validation, progress feed, Owner Brief, evidence charts, and PDF/Markdown export.
- **Evaluation:** planted-anomaly benchmark, hierarchical vs single-agent ablation, guardrail tests, cost/latency report.

## How to run

1. Click **[Open in Colab]** above, or upload `BizPilot.ipynb` to Google Colab.
2. **Runtime \u2192 Restart and run all** (cells 1\u201311 build a working demo).
3. Add your API key in Colab **Secrets** as `GOOGLE_API_KEY` (Gemini) or `OPENAI_API_KEY`. Without a key the notebook still runs in deterministic demo mode.
4. Launch the Gradio UI (cell 16) for the interactive demo.

## Project plan

Implemented per `Project_Plan/BizPilot_Single_Notebook_Implementation_Guide.md` \u2014 the single-notebook cell-by-cell map (cells 0\u201318).

## Deliverables

- `BizPilot.ipynb` \u2014 clean, fully executable notebook (validated with nbformat; all code cells execute)
- Deterministic tools + hierarchical CrewAI crew (manager + five workers, 2+ tools each)
- Gradio UI with upload, validation, progress feed, Owner Brief, evidence, export
- Planted-anomaly benchmark, ablation, guardrails, cost/latency evaluation
- PDF / Markdown export of the Owner Brief
- Architecture diagram, responsible-AI & limitations section

## Notes

- The Gradio share link expires (~72 hours); launch it only for the live demo.
- API keys belong in Colab Secrets only; never commit them.
- Built with pinned dependency versions (Cell 1) so "Restart and run all" is reproducible. Pinned versions are chosen to be compatible with Python 3.13 (e.g. `crewai==1.15.50`).

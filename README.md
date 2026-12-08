# BizPilot \u2014 AI Chief of Staff for Small Business

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UzairKahnx/BizPilot/blob/master/BizPilot.ipynb)

BizPilot reads a small business's sales, inventory, expenses, and customer reviews, then produces a one-page **Owner Brief**: a business health score, the top 3 actions for today, and the money impact of each.

## What it is

**One notebook (`BizPilot.ipynb`) that builds, tests, and generates a local web app (`bizpilot_app.py`).** The app lets a user upload their own business data, processes all of it efficiently, and shows the results in a polished Streamlit dashboard.

**Stack:** Python 3.11+, CrewAI (`Process.hierarchical`), pandas, Plotly, Streamlit

## Architecture

```mermaid
flowchart TD
    A[BizPilot.ipynb] -->|%%writefile| B[bizpilot_app.py]
    B -->|streamlit run| C[http://localhost:8501]
    A -->|imports| B
    B --> D[Upload + validate + run]
    D --> E[Owner Brief dashboard]
    E --> F[Export PDF / Markdown]
```

## How the pieces fit

| Part | Role |
|---|---|
| **Notebook** | The technical story: data generator, tools, agents, evaluation, ablation, cost report. Writes the app file and launches it. |
| **App file** | The product: upload data, validate, run the crew, view the dashboard, export. |
| **One source of truth** | Tools and crew code live in `bizpilot_app.py`. The notebook imports them, so the demo and the evaluation use identical logic. |

## How to run

### Locally (recommended for the app demo)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
pip install jupyter
jupyter notebook BizPilot.ipynb
```

1. Set your LLM API key as an environment variable or `.env` entry (never inside a cell): `GOOGLE_API_KEY` (Gemini) or `OPENAI_API_KEY`.
2. Run all cells. The notebook writes `bizpilot_app.py` and `.streamlit/config.toml`, then launches the app.
3. Or run the app yourself: `streamlit run bizpilot_app.py`
4. Open `http://localhost:8501`, click **Use sample business**, then **Run analysis**.
5. To test your own data: upload your files in the sidebar and run again.

### On Google Colab

Colab has no direct browser access to a Streamlit port, so the app needs a tunnel (for example `cloudflared`), which can be unreliable. Use Colab for the technical walkthrough (cells 0\u201310) and run the app locally for the demo.

## App screens

| Tab | Contents |
|---|---|
| **Overview** | KPI cards (health score, money at risk, recoverable, cash runway, stock-out risk); top 3 actions with urgency tags and "Why?" expander |
| **Actions** | All findings ranked by money impact, with evidence rows, formula, and producing agent |
| **Sales** | Trend line, top/bottom products, anomaly markers |
| **Inventory** | Days-of-stock bar chart with reorder threshold, reorder table |
| **Cash** | Runway projection vs upcoming bills, true margin per product |
| **Customers** | Rating trend, complaint theme counts, quote evidence |
| **Market** | Price gap vs competitors |
| **What-if** | Sliders (price change %, extra order) that recompute impact instantly \u2014 no LLM call |
| **Export** | Download Owner Brief as PDF and Markdown, findings as CSV |

## Project plan

Implemented per `Project_Plan/BizPilot_Notebook_and_Local_App_Guide.md` \u2014 the notebook and local-app specification (cells 0\u201312).

## Deliverables

- `BizPilot.ipynb` \u2014 clean, fully executable notebook (validated with nbformat; all code cells execute)
- Generated `bizpilot_app.py` and `.streamlit/config.toml`
- Synthetic sample dataset with planted anomalies + ground truth
- Working hierarchical crew (Business Lead manager + five workers, 2+ tools each)
- Local app: upload, validation, progress feed, dashboard, what-if, export
- Evaluation: planted-anomaly benchmark, number correctness, cost/latency, guardrails
- PDF / Markdown export of the Owner Brief
- Architecture diagram, responsible-AI & limitations section

## Notes

- The Gradio-based version has been replaced by this Streamlit local-app architecture per the updated guide.
- The Gradio share link limitation no longer applies; the app runs locally on your machine.
- API keys belong in environment variables / `.env` only; never commit them.
- Built with pinned dependency versions (Cell 1) compatible with Python 3.13 (e.g. `crewai==1.15.50`).

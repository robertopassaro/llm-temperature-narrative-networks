# LLM Temperature and Narrative Semantic Networks

This project investigates how the **sampling temperature** of a large language model affects the structural properties of semantic networks built from AI-generated narratives. Using Mistral AI to generate story continuations at varying temperatures, we construct forma mentis networks via EmoAtlas and analyse how network topology changes as a function of temperature and prompt complexity.

## Research design

- **Model**: `mistral-small-latest`
- **Temperatures**: 0.001, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5
- **Prompts**: two story-continuation prompts differing in contextual richness (`prompt_complex`, `prompt_vague`)
- **Runs**: 10 independent runs × 100 completions per temperature/prompt combination
- **Networks**: EmoAtlas forma mentis networks built from each generated text
- **Metrics**: nodes, edges, density, average degree, max degree, clustering coefficient, average shortest path length, modularity
- **Statistics**: two-way ANCOVA (temperature × prompt type) per metric

## Pipeline

| Script | What it does |
|---|---|
| `main.py` | Calls the Mistral API to generate story completions, then builds EmoAtlas edge lists for each output |
| `networks_analysis.py` | Loads edge lists, computes structural graph metrics in parallel, saves `results/network_metrics.csv` and bar-chart visualizations |
| `stats.py` | Runs two-way ANCOVA on each metric, saves per-metric tables and regression plots |

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
python -c "import nltk; nltk.download('wordnet')"
```

**Python version**: 3.12

### API keys

Copy `.env.example` to `.env` and add your Mistral API key(s):

```bash
cp .env.example .env
```

Multiple keys are supported and will be rotated automatically on rate limits.

## Running

Run the scripts in order:

```bash
python main.py              # generate texts + build edge lists
python networks_analysis.py # compute network metrics
python stats.py             # run ANCOVA and produce plots
```

Results are saved to `results/`:
- `network_metrics.csv` — per-network structural metrics
- `ancova_summary.csv` — combined ANCOVA summary across all metrics
- `ancova_tables/` — per-metric ANCOVA tables
- `visualizations/` — bar charts of metrics by temperature
- `regressions_plots/` — regression plots by temperature and prompt type

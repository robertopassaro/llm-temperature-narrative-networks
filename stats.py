import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf

# =============================================================================
# Settings
# =============================================================================
RESULTS_DIR = 'results'
FILENAME = 'network_metrics.csv'
OUTPUT_SUMMARY_CSV = 'ancova_summary.csv'
OUTPUT_TABLES_DIR = os.path.join(RESULTS_DIR, 'ancova_tables')
REG_PLOTS_DIR = os.path.join(RESULTS_DIR, 'regressions_plots')

# List of network metrics
METRICS = ['nodes', 'edges', 'density', 'avg_deg',
           'max_deg', 'clustering', 'path_len', 'modularity']

# Ensure output directories exist
os.makedirs(OUTPUT_TABLES_DIR, exist_ok=True)
os.makedirs(REG_PLOTS_DIR, exist_ok=True)

# =============================================================================
# Load and preprocess data
# =============================================================================
raw_df = pd.read_csv(os.path.join(RESULTS_DIR, FILENAME))
if 'method' in raw_df.columns:
    df = raw_df[raw_df.method == 'emoatlas'].copy()
else:
    df = raw_df.copy()

# Significance star helper
def significance_star(p):
    if pd.isna(p): return ''
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''

# =============================================================================
# ANCOVA tables: classical two-way ANCOVA output
# =============================================================================
for outcome in METRICS:
    formula = f"{outcome} ~ C(prompt_type) * temperature"
    # Fit OLS
    model = smf.ols(formula, data=df).fit()
    # Type II ANOVA
    anova = sm.stats.anova_lm(model, typ=2)

    # Prepare table: compute Mean Square, include Sum Sq, df, Mean Sq, F, p
    table = anova[['sum_sq', 'df', 'F', 'PR(>F)']].copy()
    table['mean_sq'] = table['sum_sq'] / table['df']
    table = table[['sum_sq', 'df', 'mean_sq', 'F', 'PR(>F)']]
    table.columns = ['Sum of Squares', 'df', 'Mean Square', 'F', 'p']

    # Add significance stars
    table['significance'] = table['p'].apply(significance_star)
    table.insert(0, 'effect', table.index)

    # Save per-metric ANCOVA table
    out_path = os.path.join(OUTPUT_TABLES_DIR, f"ancova_{outcome}.csv")
    table.to_csv(out_path, index=False)

# =============================================================================
# Combine into a single summary CSV
# =============================================================================
summary_list = []
for outcome in METRICS:
    per = pd.read_csv(os.path.join(OUTPUT_TABLES_DIR, f"ancova_{outcome}.csv"))
    per.insert(0, 'outcome', outcome)
    summary_list.append(per)
summary_df = pd.concat(summary_list, ignore_index=True)
# Save summary
summary_df.to_csv(os.path.join(RESULTS_DIR, OUTPUT_SUMMARY_CSV), index=False)

# =============================================================================
# Visualization: individual regression plots
# =============================================================================
sns.set_theme(style='darkgrid', palette=['#1f77b4','#ff7f0e'], font_scale=1.1)
colors = {'prompt_complex':'#1f77b4','prompt_vague':'#ff7f0e'}
for metric in METRICS:
    fig, ax = plt.subplots(figsize=(8,6))
    for pt, col in colors.items():
        sub = df[df.prompt_type == pt]
        ax.scatter(sub['temperature'], sub[metric], alpha=0.6, label=pt, color=col)
        sns.regplot(x='temperature', y=metric, data=sub, scatter=False, ci=95,
                    line_kws={'linewidth':2,'color':col}, ax=ax)
    ax.set(xlabel='Temperature', ylabel=metric.replace('_',' ').title(),
           title=f"{metric.replace('_',' ').title()} by Temperature and Prompt Type")
    ax.legend(title='Prompt Type')
    plt.tight_layout()
    fig.savefig(os.path.join(REG_PLOTS_DIR, f"regression_{metric}.png"), dpi=300)
    plt.close(fig)
    print(f"Saved regression plot for {metric}")



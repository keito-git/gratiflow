# GratiFlow: Design and Simulation of a Multi-Agent LLM Architecture with a Scaffolding-Fading Controller for Positive Reframing

A scaffolding-fading multi-agent LLM framework for positive reframing skill internalization through gratitude journaling.

## Overview

GratiFlow coordinates four specialized agents to adaptively control scaffolding intensity from high (modeling) to low (independent production) based on the Spontaneous Reframing Rate (SRR). The framework is designed to promote users' autonomous cognitive reframing skills rather than providing AI-generated reframes.

### Four-Agent Architecture

1. **Savoring Agent** - Generates deepening questions to elaborate on positive aspects of journal entries
2. **Reframing-Coach Agent** - Prompts reframing at adaptive scaffolding levels (High/Mid/Low)
3. **Affect-Analysis Agent** - Judges whether user-produced reframing qualifies as spontaneous (SRR rubric R1-R3/F1-F5)
4. **Curriculum-Progress Agent** - Tracks skill estimates and manages scaffolding transitions

## Repository Structure

```
gratiflow-release/
├── python/                 # Experiment and analysis scripts
│   ├── generate_and_run_ext_study1_fixed.py   # Main experiment script
│   ├── ext_sensitivity_analysis.py            # Sensitivity analysis (4 regimes)
│   ├── dry_run_ext_study1_fixed.py            # Dry-run screening
│   ├── generate_figures_ext_study1_fixed.py   # Figure generation
│   ├── srr_human_validation_*.py              # SRR instrument validation
│   ├── srr_realdata_*.py                      # Real-data validation (Ziems et al.)
│   ├── analyze_*.py                           # Analysis scripts
│   ├── latent_skill_model.py                  # Latent skill model definition
│   ├── personas_ext_study1.json               # Persona parameter definitions
│   └── figures/                               # Figure generation scripts
├── analysis/               # Revision analyses A1-A16 (see below)
│   ├── A9_round2_verification.py              # Recomputes every reported number
│   ├── A11_rescore_gated_srr.py               # Gated re-scoring of the 228 sessions
│   ├── A12_prompt_language_validation.py      # Prompt x language agreement
│   ├── A13_runtorun_replicate.py              # Same-seed replicate run
│   ├── A14_session_table.py                   # Per-session table (280 rows)
│   ├── A16_final_check.py                     # 65 mechanical checks
│   ├── results/                               # JSON/Markdown outputs, A14_sessions.csv
│   ├── raw_judgments/                         # Frozen judge outputs (see below)
│   └── figures/                               # Figures as published
├── data/
│   ├── raw/                # Raw LLM responses and public datasets
│   │   ├── synthetic_users_*_raw_responses.json  # Synthetic simulation outputs
│   │   └── srr_realdata_ziems2022/               # Ziems et al. (2022) sample
│   ├── processed/srr_human_validation/           # First annotator's labels (N=70)
│   └── annotator2_package/                       # Second annotator's package and labels
├── requirements.txt
├── LICENSE                 # MIT License
└── .gitignore
```

### Deposited judgments and annotations

The frozen records behind the numbers reported in the article:

| Path | Contents |
|---|---|
| `analysis/raw_judgments/b1_*.json`, `b2_*.json` | Judgments of the four judge families on the validation set and on the stored sessions |
| `analysis/raw_judgments/A11_gated/` | Gated re-scoring, pass 1 (228 sessions) |
| `analysis/raw_judgments/A11_gated_seed7/` | Gated re-scoring, pass 2 under a different judge seed (228 sessions) |
| `analysis/raw_judgments/A12_prompt_lang/` | Prompt-by-language validation, 6 cells x 70 items (420 judgments) |
| `analysis/raw_judgments/A13_replicate/` | Same-seed replicate of the adaptive-fading condition |
| `analysis/results/A14_sessions.csv` | Scaffold level, negative-description count, attempt flag and session SRR for all 280 sessions |
| `data/processed/srr_human_validation/` | First annotator's labels on the 70 validation items |
| `data/annotator2_package/` | Second annotator's instructions, blank sheet, calibration items and returned labels |
| `data/processed/replication_round3/A18_published_pipeline_5runs.tar.gz` | Five replicate runs of the published pipeline at the submitted run's seed (10 personas x 14 sessions x 2 conditions each) |
| `data/processed/replication_round3/A21_stabilised_signal_5runs.tar.gz` | Five replicate runs with the in-loop verdict replaced by a majority of three gated calls |
| `data/processed/replication_round3/A25_replication.json` | Per-run and per-persona summary computed from both sets of replicates |

The replication study of Section 5.4 is reproduced with the scripts below. `A18` and `A21`
each take one replicate and one condition per invocation, `A25` collects whatever is
complete and writes the summary, and `A28` draws Figure 6.

```bash
python analysis/A18_replicated_pipeline.py --rep 1 --condition adaptive-fading
python analysis/A21_stabilised_pipeline.py --rep 1 --condition adaptive-fading
python analysis/A25_replication_analysis.py
python analysis/A28_replication_figure.py
```

Both sets of replicates reached the same model through OpenRouter rather than the vendor's
own endpoint; `analysis/A22_robust_call.py` holds that route and the retry wrapper. The
model identifier is unchanged from the submitted run.

None of these files contains personal data. The scripts under `analysis/` expect
`OPENAI_API_KEY` in the environment and resolve their data paths relative to the
project root shown above.

## Demos

Two small programs let you see the system work before reading the code.

**No key, no cost.** `demo/replay_controller.py` replays the sessions released here through
the fading controller and prints what it saw and what it decided, session by session:

```bash
python demo/replay_controller.py --persona P3
```

P3 attempts nothing for ten sessions, succeeds twice in one, and the scaffold drops two
levels at once, because the moving average has a single session to average. Section 6.1 of
the paper discusses that failure mode; the demo lets you watch it.

**One session against a model**, about US$0.01: `demo/run_one_session.py` prints every turn
of a session, including the SRR judgment under the rubric.

```bash
export OPENAI_API_KEY=sk-...
python demo/run_one_session.py --persona P5 --scaffold low
```

See [demo/README.md](demo/README.md) for what each one shows and what neither of them shows.

## Setup

### Prerequisites

- Python 3.10+
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/keito-git/gratiflow.git
cd gratiflow

# Create .env file with your API key
echo "OPENAI_API_KEY=your_api_key_here" > .env

# Install Python dependencies
pip install -r requirements.txt
```

## Reproducing the Experiments

### Synthetic Simulation (Main Experiment)

```bash
# Run the main experiment (10 personas x 2 conditions x 14 sessions)
python python/generate_and_run_ext_study1_fixed.py

# Generate figures
python python/generate_figures_ext_study1_fixed.py

# Run sensitivity analysis (4 multiplier regimes, 20 seeds)
python python/ext_sensitivity_analysis.py
```

### SRR Instrument Validation

```bash
# Run LLM judge on public dataset (N=70)
python python/srr_human_validation_llm_judge_r2_clarified.py

# Compute agreement metrics
python python/srr_human_validation_compare_r2_clarified.py
```

## Key Results

These are the figures reported in the journal version of this work. They supersede
the numbers shown in earlier revisions of this README, which are listed at the end
of this section so that the change is auditable.

Every reported difference belongs to one of three implementations, and the three
measure different things:

- **(i) Latent skill model, observed skill set equal to the latent state.**
  Mean A-B = **+0.099** over 20 paired seeds (SD = 0.062, Monte Carlo 95% interval
  [+0.070, +0.128], MCSE = 0.014), A > B in 18 of 20 seeds. The moving-average
  window is inert by construction under this implementation.
- **(ii) Latent skill model, controller-faithful estimator (the deployed controller).**
  Mean A-B = **+0.074** at the deployed window W = 5 (SD = 0.072, Monte Carlo 95%
  interval [+0.040, +0.108]), A > B in 18 of 20 seeds. This is the primary
  mechanism estimate.
- **(iii) Full LLM pipeline, single seed, ten personas.**
  A-B = **+0.117** (direction in 7 of 10 personas) under the rubric-gated SRR that
  the paper's Equation (1) defines; a second scoring pass gives +0.192 (6 of 10).
  **This contrast is not evidence of a condition effect.** Re-running one condition
  at the same seed moves per-persona values by 0.175 on average, and the scaffold
  trajectory is reproduced for only 1 of 10 personas.

Other results:

- **Flat regime:** A-B = 0.000 exactly, in all 173 parameter cells (a mathematical
  necessity that confirms assumption dependence).
- **Reversed regime:** A-B = -0.140 (sign inversion).
- **Scaffold transitions:** confirmed in 9 of 10 personas.
- **SRR instrument validation (N = 70):** Cohen's kappa = 0.430 for the
  *instrument-validation* prompt on English items. This does **not** characterise
  the deployed judge, which reaches kappa = 0.063 (English) and 0.146 (Japanese) on
  the same items. The rubric-gated judge used for result (iii) reaches 0.378 and
  0.383, against 0.422 between two human annotators.

### Superseded numbers

Earlier revisions of this README reported "Paired RNG Analysis (20 seeds): Mean
A-B = +0.081 (SD = 0.102), A > B in 80% of seeds" and a reversed regime of -0.092.
Two corrections apply. That analysis drew separate random streams for the two
conditions, so it was **not** paired despite the label; the corrected paired value
is +0.099. The figure also belongs to an intermediate analysis stage, not to the
conference short paper. Both corrections are disclosed in the journal version.

## External Data

This project uses the [Positive Psychology Frames](https://github.com/SALT-NLP/positive_reframing) dataset by Ziems et al. (2022), available under CC BY-SA 4.0.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Citation

If you use this code or data, please cite:

```bibtex
@article{inoshita2026gratiflow,
  title={GratiFlow: An Affect-Aware Multi-Agent Cognitive Architecture for Scaffolding Fading toward Internalization of Positive Reframing Skills},
  author={Inoshita, Keito},
  journal={Journal of Ambient Intelligence and Humanized Computing},
  year={2026},
  note={Under review}
}
```

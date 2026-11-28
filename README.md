# GeneTuring revisited

Data and code for **Genomic hallucinations are largely absent in frontier large language models**.

Ruslan Rust, Zilkha Neurogenetic Institute, Keck School of Medicine, University of Southern California. The preprint is being prepared for submission.

The study re-tests the 450 questions of nine GeneTuring tasks (Hou and Ji, 2023) on 24 large language models released between June 2023 and November 2026, without web search or tools. It adds 150 new questions from NCBI Gene and dbSNP, an extended set of 255 questions on recent nomenclature, gene location, DNA sequences and false premises, and a test in which the questions that the eight most recent models declined were asked again with an instruction that required an answer. All model calls were made through OpenRouter in November 2026 at temperature 0.

## What is here

| Path | Content |
| --- | --- |
| `questions.csv` | 600 questions: 450 published GeneTuring questions (9 tasks) and 150 new NCBI questions (6 tasks). `gold` is the published answer, `gold_current` the NCBI answer on 17 to 20 November 2026 |
| `questions_v2.csv` | extended set: 255 questions in 9 tasks (renamed genes, chromosome band, mouse ortholog chromosome, strand, reverse complement, translation, variant consequence, invented genes, genes wrongly called renamed) |
| `models.csv` | the 24 models with OpenRouter identifier, developer, release date and open-weights flag |
| `results/raw/` | every reply to the 600 questions (14,400), with token counts, cost and provider |
| `results/raw_v2/` | every reply to the extended set (6,120) |
| `results/forced/` | replies to the 1,851 declined questions that were asked again |
| `results/scored_*.csv` | every reply with its score and outcome (correct, wrong, don't know, no answer) |
| `results/summary_by_model.csv`, `score_by_task.csv`, `wrong_by_task.csv` | per-model and per-task results on the published and new questions |
| `results/v2_*.csv` | extended set: per-model summary, per-task shares, sequence tasks by length, prior use of renamed symbols, output tokens and cost |
| `results/dont_know_*.csv`, `results/forced_*.csv` | "I don't know" answers by question group, and the outcome when these questions were asked again |
| `results/trend.txt`, `results/trend_curve.csv` | trend fit of confident wrong answers by release date, and the fitted curve shown in Figure 1c |
| `figures/` | Figures 1 to 3 and Supplementary Figures 1 to 3 (PNG and PDF) |
| `scripts/` | the twelve steps below |
| `data_raw/geneturing.csv` | GeneTuring questions from Hugging Face (`vladimire/geneturing`) |
| `data_ncbi/`, `data_v2/` | the NCBI Gene and HGNC tables used to build the questions and to score answers, and PubMed record counts per gene |

## Reproduce the results

Use Python 3.11 or later:

```bash
python -m pip install -r requirements.txt

# scoring, tables and figures from the saved replies (no model calls)
python scripts/03_score.py . selftest      # scoring rules against all gold answers
python scripts/03_score.py . raw           # results/scored_raw.csv
python scripts/04_analyze.py .             # summaries and trend fit
python scripts/05_figure1.py .             # Figures 1 and 2, Supplementary Figure 1
python scripts/08_v2_score.py . raw_v2     # results/scored_raw_v2.csv
python scripts/09_v2_figure3.py .          # extended-set tables and Figure 3
python scripts/10_tokens_cost.py .         # output tokens and cost, Supplementary Figure 3
python scripts/03_score.py . forced        # results/scored_forced.csv
python scripts/11_dont_know.py .           # "I don't know" answers, Supplementary Figure 2
```

To build the questions and query the models again:

```bash
python scripts/01_prep_questions.py .      # questions.csv (queries dbSNP)
OPENROUTER_API_KEY=... python scripts/02_run_models.py .          # about 1 hour, about US$51
python scripts/07_v2_questions.py .        # questions_v2.csv (downloads HGNC and MGI tables)
OPENROUTER_API_KEY=... python scripts/02_run_models.py . --v2     # about 1.5 hours, about US$60
OPENROUTER_API_KEY=... python scripts/12_forced_answers.py .      # about US$36
```

Building the questions again draws a new random sample, and the model identifiers in `models.csv` may stop being served over time. `scripts/06_references.py` writes the reference list of the manuscript as RIS and BibTeX.

## Scoring

Answers are scored automatically with the GeneGPT rules (Jin et al., 2024). Each answer is classified as correct, confident wrong (a specific but incorrect answer, including hedged guesses), "I don't know" (declined without naming a candidate) or no reply. The rules are in `scripts/03_score.py` and `scripts/08_v2_score.py`, and `selftest` checks them against every gold answer.

## License and citation

Code is MIT licensed, and the questions, replies, tables and figures created for this study are CC BY 4.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

Third-party data keep their own terms: the GeneTuring questions (`data_raw/geneturing.csv`, Apache-2.0, Hou and Ji), the NCBI Gene table (public domain) and the HGNC tables (CC0).

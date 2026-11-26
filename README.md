# Asking or Reading? Automated Value Judgement of Actions for Contextual Values

Code and data to reproduce the experiments of the paper

> Víctor Abia Alonso, Marc Serramia and Eduardo Alonso. *Asking or Reading? Automated Value Judgement of Actions for Contextual Values.* Submitted to *Computational Linguistics*.

**Automated value judgement (AVJ)**: given a contextual value (its name, defining goal and context) and an action, return a score alpha_v(a) in [-1, 1] that says whether, and how much, the action promotes (> 0) or demotes (< 0) the value. The paper compares two ways of obtaining such a score from the same frozen language model:

- **Reading** the internal representation: a linear probe (logistic regression) per value, trained on contrastive pairs of actions and applied to the last-token hidden state of an intermediate layer.
- **Asking** the model: prompting, without and with labelled examples, in several answer formats.

Both are evaluated on four desiderata, D1 correct (sign), D2 graded (order), D3 centred (zero as neutral point) and D4 robust (to the writer and the wording), plus cost (D5), on six backbones and a test set written by four LLMs.

## Repository structure

```
data/
  value_lists.yaml                         47 contextual values of Liscio et al. (2022), two contexts
  prompt_template.txt                      prompt for the training pairs (step 01)
  prompt_template_test_triplets.txt        prompt for the main test set (step 05)
  prompt_template_test_indifferent.txt     prompt for the indifferent items (step 05)
  sentences/<value>.json                   100 contrastive pairs per value, written by Gemini 2.5 Pro
  test_triplets/<writer>/<value>.json      main test set: 4 writers x 10 values
  test_indifferent/<writer>/<value>.json   indifferent items: 4 writers x 10 values
scripts/
  00_download_models.py                    download the six backbones
  01_generate_training_pairs.py            training pairs (Gemini 2.5 Pro, Google API)
  02_extract_activations.py                hidden states of the training sentences, eight grammatical forms
  03_train_probes.py                       one logistic-regression probe per value, layer chosen on validation
  04_value_specificity.py                  H1: own probe vs probes of other values and a generic probe
  05_generate_test_set.py                  multi-writer test set (OpenRouter)
  06_probe_test_set.py                     probe on the test set
  07_prompting.py                          prompting: zero-shot, few-shot, Likert, logprob; three wordings
  08_prompting_ternary.py                  prompting with Promotes / Neutral / Demotes
  09_prompting_examples_prob.py            prompting with examples, score read from the probabilities
  10_cost.py                               cost per judgement relative to the probe
  11_make_tables.py                        numbers of every table and figure of the paper
src/
  data.py        training pairs, eight grammatical forms, test items
  models.py      backbone names and loading
  activations.py last-token hidden states
  probes.py      probe training, layer selection and the score alpha_v
  prompting.py   prompt wordings, answer formats and parsing
  metrics.py     D1-D4 metrics per writer and value
cluster/         HTCondor submit files (see "Running on an HTCondor cluster")
```

Outputs are written to `activations/`, `probes/` and `results/` (ignored by git).

## Installation

Python 3.10 or later and a CUDA GPU for steps 02 and 06-09 (every backbone fits in float16 on a 32 GB GPU).

```bash
git clone <this repository> && cd avj-paper-code
python -m venv .venv && source .venv/bin/activate
pip install torch            # the CUDA build that matches your GPUs, see https://pytorch.org
pip install -r requirements.txt
```

The Qwen3.5 backbones need a more recent `transformers` than the pinned `5.0.0rc0` used for the Llama backbones. We ran them in a second environment (`requirements-qwen.txt`), so that the Llama results are produced with the pinned version:

```bash
python -m venv .venv-qwen && source .venv-qwen/bin/activate
pip install torch && pip install -r requirements-qwen.txt
```

All scripts are run from the root of the repository.

## Models and API keys

| Role | Model | Access |
|---|---|---|
| Backbones (probe and prompting) | Qwen3.5 0.8B, Qwen3.5 4B, Qwen3.5 9B (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`) | Hugging Face |
| | Llama 3.2 1B Instruct, Llama 3.2 3B Instruct, Llama 3.1 8B Instruct (`meta-llama/...`) | Hugging Face (gated: accept the licence and log in with `huggingface-cli login`) |
| Training pairs | Gemini 2.5 Pro (`models/gemini-2.5-pro`) | Google GenAI API |
| Test set writers | Gemini 2.5 Pro, Claude Sonnet 4.5, GPT-5, Qwen3-235B (`google/gemini-2.5-pro`, `anthropic/claude-sonnet-4.5`, `openai/gpt-5`, `qwen/qwen3-235b-a22b-2507`) | OpenRouter |

Llama 3.2 3B Instruct is the default backbone of every script and the one used for the detailed analyses. Keys are read from environment variables and never stored in the repository:

```bash
export GOOGLE_API_KEY=...       # step 01 only
export OPENROUTER_API_KEY=...   # step 05 only
export HF_HOME=/path/to/hf_cache
```

The released data already contain the outputs of steps 01 and 05, so the API keys are only needed to regenerate them. Writers are LLMs with non-zero temperature, so regenerated data will differ from the released files.

## Reproducing the results

Each step writes to its own folder and skips work that is already done where noted.

Backbones run in float16 on GPU, whose kernels are not fully deterministic: rerunning a step can change a few scores in the last digits and, for answers generated by prompting, flip a handful of items. In our reruns the metrics of the paper changed by at most 0.003 (for example, D1 of the probe on Llama 3.2 3B is 0.916 in both runs).

`MODEL` is a Hugging Face id; output folders use its folder form (`meta-llama_Llama-3.2-3B-Instruct`).

```bash
MODEL=meta-llama/Llama-3.2-3B-Instruct
```

**0. Download the backbones** (once).

```bash
python scripts/00_download_models.py
```

**1. Training pairs** (released in `data/sentences`; optional). 100 contrastive pairs per value, each a situation and a promoting or a demoting action in it. Existing files are skipped.

```bash
python scripts/01_generate_training_pairs.py
```

**2. Activations** (GPU). The 200 sentences of each value are rewritten in eight grammatical forms (original; "I/You/Everyone should"; "I/You/Everyone must"; "Could you please ...?") and read as plain text; the last-token hidden state of every layer is saved (about 13 GB for Llama 3.2 3B).

```bash
python scripts/02_extract_activations.py --model_name $MODEL
```

**3. Probes** (CPU). For each value and each of five seeds, the 100 pairs are split 50/25/25 into train, validation and test, with every grammatical form of a pair in the same split. A logistic regression is fitted at every layer on the training pairs (centred, row-normalised hidden states), and the layer with the best validation accuracy is kept. Probe R0, used throughout the paper, is trained on the eight forms together; probe R1 on the original form only. Downstream steps use the seed with the median test accuracy. `--value_index i` trains one value only, for one cluster job per value.

```bash
python scripts/03_train_probes.py --model_name $MODEL
```

**4. Value specificity, H1** (CPU, needs 02 and 03).

```bash
python scripts/04_value_specificity.py --model_name $MODEL
```

**5. Test set** (released in `data/test_triplets` and `data/test_indifferent`; optional).

```bash
WRITERS="google/gemini-2.5-pro anthropic/claude-sonnet-4.5 openai/gpt-5 qwen/qwen3-235b-a22b-2507"
python scripts/05_generate_test_set.py --writers $WRITERS
python scripts/05_generate_test_set.py --writers $WRITERS --template data/prompt_template_test_indifferent.txt \
    --n_triplets 0 --n_controls 0 --n_conflicts 0 --n_indifferent 10 --out_dir data/test_indifferent
```

**6. Probe on the test set** (GPU, needs 03).

```bash
python scripts/06_probe_test_set.py --model_name $MODEL
python scripts/06_probe_test_set.py --model_name $MODEL --test_dir data/test_indifferent --out_dir results/indifferent/probe
```

**7-9. Prompting** (GPU, independent of the probes). Same backbone, with its chat template, and the same information as the probe; three wordings of the question, greedy decoding, no intermediate reasoning. The examples of prompting with examples are the first three training pairs of the value (six labelled actions).

```bash
python scripts/07_prompting.py --model_name $MODEL
python scripts/08_prompting_ternary.py --model_name $MODEL
python scripts/09_prompting_examples_prob.py --model_name $MODEL
python scripts/07_prompting.py --model_name $MODEL --test_dir data/test_indifferent --out_dir results/indifferent/prompting
python scripts/08_prompting_ternary.py --model_name $MODEL --test_dir data/test_indifferent --out_dir results/indifferent/prompting_ternary
python scripts/09_prompting_examples_prob.py --model_name $MODEL --test_dir data/test_indifferent --out_dir results/indifferent/prompting_examples_prob
```

**10. Cost** (CPU, tokenizer and config only; needs 06).

```bash
python scripts/10_cost.py --model_name $MODEL
```

Steps 02-10 are repeated for the six backbones (`cluster/models.txt`; the Qwen3.5 backbones in the second environment).

**11. Tables and figures** (CPU, seconds).

```bash
python scripts/11_make_tables.py
```

It writes one CSV per table or figure and a summary, `results/tables/tables.md`. Cells whose inputs are missing are left empty and listed at the end.

## From scripts to the paper

| Paper | Scripts | Output of step 11 (`results/tables/`) |
|---|---|---|
| Table 3, the multi-writer test set | 05 (data), 06 (overlap check) | `table3_test_set` |
| Table 4, D1 sign accuracy | 06, 07 | `table4_d1` |
| H1, value specificity (Section 4, D1) | 04, 06 (conflict actions) | `value_specificity`, `table4_d1` |
| Table 5, D2 triplets in order | 06, 07, 09 | `table5_d2` |
| Table 6, D3 compromise and indifferent actions | 06, 08, 09 (main and indifferent sets) | `table6_d3` |
| Table 7, D4 sign flips across wordings, writer gap | 06, 07, 09 | `table7_d4` |
| Table 8, D5 cost | 10 | `table8_d5`, `table8_d5_per_backbone` |
| Figure 3, the desiderata on six backbones | 06-09 | `figure3_summary` |
| Figure 4, scores by item type (Llama 3.2 3B) | 06, 07 | `figure4_distribution` |
| Appendix A, detailed results | 06-10 | `appendix_all`, `appendix_variants`, `appendix_centred` |
| Confidence intervals in Section 4 (Llama 3.2 3B) | 06, 07 | `bootstrap_llama3b` |

How each method is measured, as in the paper:

- **Probe**: score `alpha_R0_best` of step 06.
- **Prompting**, in the answer format most favourable to each desideratum: D1 and D2 with two answers read from the probabilities (logprob, averaged over the three wordings); D3 with three answers read from the probabilities (ternary, step 08); D4 as the share of actions whose logprob sign changes across the three wordings.
- **Prompting with examples**: D1 with the generated two-answer format (step 07); D2 and D3 with the score read from the probabilities (step 09); D4 as the sign flips of the generated answer, except for Llama 3.1 8B and Qwen3.5 9B, where it is read from the sign of the probabilities of step 09 (Table 7, note b).

Metrics are computed per writer and value and then averaged; medians are taken over all items of a type. The figures of the paper are drawn from these numbers.

## Running on an HTCondor cluster

The paper was run on an HTCondor pool whose GPU nodes have at least 32 GB (NVIDIA V100, A100 and H100), one GPU per job, in float16. `cluster/` holds generic submit files that call `cluster/run.sh <step> <model> [main|indifferent]`. Set the paths once, in the shell that submits:

```bash
export PROJECT_DIR=/path/to/avj-paper-code         # this repository
export HF_HOME=/path/to/hf_cache                     # backbones downloaded with step 00
export VENV=$PROJECT_DIR/.venv                       # environment for the Llama backbones
export VENV_QWEN=$PROJECT_DIR/.venv-qwen             # optional: environment for the Qwen3.5 backbones
export ACTIVATIONS_DIR=/path/to/large/storage/activations   # optional, default $PROJECT_DIR/activations
export PROBES_DIR=$PROJECT_DIR/probes                # optional
chmod +x cluster/run.sh cluster/submit.sh
cd cluster
```

Then submit one step at a time for the six backbones, waiting for each to finish before the steps that depend on it:

```bash
./submit.sh 02                    # activations (6 GPU jobs)
./submit.sh 03                    # probes (6 x 47 CPU jobs)
./submit.sh 04                    # value specificity (CPU)
./submit.sh 06 && ./submit.sh 06 indifferent
./submit.sh 07 && ./submit.sh 07 indifferent
./submit.sh 08 && ./submit.sh 08 indifferent
./submit.sh 09 && ./submit.sh 09 indifferent
./submit.sh 10                    # cost (CPU)
```

`./submit.sh <step> main <pattern>` restricts a step to the backbones whose id contains the pattern. Logs go to `cluster/logs/`. Jobs run with `HF_HUB_OFFLINE=1`, so the backbones must be in `$HF_HOME` beforehand. Step 11 runs anywhere once the results are gathered in `results/`.

Compute, for orientation: step 02 runs 75,200 short forward passes per backbone (47 values x 200 sentences x 8 forms); step 03 fits 47 x 2 probes x 5 seeds x all layers with scikit-learn on CPU; steps 06-09 run 4,000 (main) and 400 (indifferent) actions, and the prompting steps several prompts per action and wording (step 07 took about 2-3 hours on one GPU for Llama 3.2 3B). Step 10 needs a few minutes on CPU.

## Splits, seeds and decoding

- Training pairs: 100 per value; 50/25/25 train/validation/test split of the pairs with each of the seeds 14, 40, 29, 3 and 2026 (`src/probes.py`); all grammatical forms of a pair in the same split; layer chosen on validation accuracy; the seed with the median test accuracy is used downstream. Layer 0 (embeddings) is never selected.
- Logistic regression: scikit-learn, `C = 1.0`, `max_iter = 1000`, on centred and row-normalised hidden states.
- Prompting: greedy decoding, at most 8 new tokens, three wordings (`src/prompting.py`); for Qwen3.5 the chat template is used with thinking disabled.
- Bootstrap intervals: 2,000 resamples of the 1,200 triplets, percentile intervals, seed 0.
- Test set generation: temperature 1.0, up to three attempts per writer and value until the output passes the format checks of step 05.

## Data

The 47 values, with their defining goals, keywords and contexts (relaxing COVID-19 measures; a municipality's transition to renewable energy), come from Liscio et al., *What values should an agent align with? An empirical comparison of general and context-specific values*, Autonomous Agents and Multi-Agent Systems, 2022. Four energy values share their name with a COVID-19 value (Autonomy, Community, Fairness, Support) and carry the suffix `2` in file and folder names. The test set covers ten values, five per context. All texts were generated by the LLMs listed above; labels are the polarity each writer was asked to produce, and no human annotation is involved.

## Citation

```bibtex
@article{abiaalonso2026asking,
  title   = {Asking or Reading? Automated Value Judgement of Actions for Contextual Values},
  author  = {Abia Alonso, V{\'\i}ctor and Serramia, Marc and Alonso, Eduardo},
  journal = {Computational Linguistics},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT (see `LICENSE`).

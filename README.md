# DramaGrow

Official benchmark and evaluation code for **DramaGrow: A Regime-Aware Benchmark for Auditing LLM Judges of Multi-Episode Drama** by Hui Zhang and Yibo Su (AAAI-27).

[Paper and appendix (arXiv)](https://arxiv.org/abs/2611.09938) · [Hugging Face dataset](https://huggingface.co/datasets/huihui1234/DramaGrow)

DramaGrow evaluates LLM judges of Chinese five-episode short dramas. The benchmark covers specification-verifiable defects, strong preferences from a five-person panel, and pairs where that panel disagrees.

## Release contents

| Path | Contents |
| --- | --- |
| `data/specifications/` | 40 story specifications across eight genres. |
| `data/scripts/` | 800 episodes. Each specification has four independently generated five-episode versions. |
| `data/interventions/` | 120 matched clean and edited scripts with intervention type and target episode metadata. |
| `data/annotations.jsonl` | 1,155 votes across 231 pairs, with exactly four fields per row. |
| `data/splits.json` | Series-level 16/8/16 train/development/test split and source slices for the 96 initial annotation pairs. |
| `data/benchmark/verifiable.jsonl` | 35 held-out pairs, including 17 knowledge-boundary violations and 18 cross-episode contradictions. |
| `data/benchmark/supermajority.jsonl` | 114 held-out pairs with at least four of five votes for one version. |
| `data/benchmark/disagreement.jsonl` | 21 held-out pairs with a 3–2 vote. |
| `code/` | Judge execution, metrics, series-clustered bootstrap inference, and exact subpanel enumeration. |
| `prompts/` | Chinese generation and intervention templates, evaluation prompts, and the core scoring rubrics. |

The JSON files and scripts use UTF-8. In the annotation file, `sample_id` identifies a pair, `annotator_id` is a stable anonymous ID, `vote` is `A`, `B`, or `tie`, and `reference_label` is `A`, `B`, or `null`. There are 480 votes from the initial set and 675 from the extension. The initial references retain the paper's eligibility rule, including its intervention manipulation check. The extension supplies the main benchmark's preference and disagreement sets.

The verifiable rows point to the full specification and two scripts and give the expected gate and modified episode numbers. The other benchmark rows contain the shared prompt context, canonical `A` and `B` script text, unit (`S`, `E`, or `F`), and the reference label where applicable. To resolve the initial pairs, pass an entry from `splits.json` → `initial_annotation_pairs` to `initial_pair_scripts` in `code/evaluate.py`. The source identifiers group episodes by generator. Judge requests contain the supplied context and script text, with reference labels and other audit metadata held out.

## Quick start

Run these commands from the repository root with Python 3.11 or later.

```bash
python -m pip install -r requirements.txt
python -B code/evaluate.py validate
python -B code/panel_analysis.py
python -B code/evaluate.py run --protocol struct --limit 2
```

The validation command prints the dataset counts. The panel command reconstructs the vote margins and exact subpanel outcomes used in Figure 5. The last command builds a two-pair request plan locally. All three commands run without credentials or a model server.

## Run a judge

Set `DASHSCOPE_API_KEY` in your environment for the default endpoint in `code/config.yaml`. For another Chat Completions endpoint, set `--base-url`, `--api-key-env`, and the model settings as needed. Check the request count before running the full benchmark. `--execute` sends model requests and may incur provider charges.

```bash
python -B code/evaluate.py run --protocol struct --execute --predictions-out struct.jsonl
python -B code/metrics.py struct.jsonl --track supermajority
python -B code/metrics.py struct.jsonl --track verifiable
```

`main` is the default track. It runs the 114 preference and 35 verifiable pairs for the single-script and original pairwise protocols. The six Table 3A configurations are `zs`, `flat`, `struct`, `direct-glm`, `geval`, and `direct-qwen`. `config.yaml` gives the model, planned repeats, retry limit, and thresholds. `--order AB` and `--order BA` support fixed-order retests for pairwise protocols.

For Table 3B, run `independent_score`, `joint_score`, and `joint_choice` with the same model and schema, each into its own file. The joint arms run both AB and BA by default. The default matched schema `v2` uses the three-repeat protocol. `--schema v3` uses the explicit output schema and defaults to one repeat. `--model-preset matched_qwen` selects the Qwen matched comparison.

```bash
python -B code/evaluate.py run --protocol independent_score --execute --predictions-out independent.jsonl
python -B code/evaluate.py run --protocol joint_score --execute --predictions-out joint-score.jsonl
python -B code/evaluate.py run --protocol joint_choice --execute --predictions-out joint-choice.jsonl
python -B code/statistical_analysis.py independent.jsonl joint-score.jsonl joint-choice.jsonl --kind matched
```

Use `--kind repeated` with the ZS, Flat, and Struct prediction files for the two-level bootstrap in Figure 3. Add `--track verifiable` for the defect metrics. For the score-gap diagnostic, collect independent and joint scores on both preference tracks, then use `--kind disagreement` on the combined files from the same model and schema. This uses repeat 0 and the intersection of valid pairs in both protocols. `--family-size 4` sets the four-contrast adjustment for matched comparisons using the explicit schema.

Prediction files use canonical labels. Each row carries `sample_id`, `protocol`, `repeat` (zero-based), `order`, `model`, and `schema`. Preference rows carry `prediction` and a signed A-minus-B `delta` when a score is available. Matched score deltas are exact fractions. Verifiable rows carry `clean` and `edited` judgments with the Boolean `fatal` flag and `episode_no` where provided. A missing side is represented by `null`. Analysis uses the full released denominator, so predictions from `--limit` are suitable for smoke checks and the unrun cases count as failures in full-benchmark metrics. Pass `--repeats` to both execution and analysis when overriding the configured repeat count.

Historical judge outputs, result files, and the private annotation evidence used in the rationale audits stay with the study records. The public package supports fresh judge runs and analysis of those outputs. Provider model revisions and sampling can affect rerun results.

## Citation and license

Please cite the arXiv paper when using the benchmark.

```bibtex
@misc{zhang2026dramagrow,
  title         = {{DramaGrow}: A Regime-Aware Benchmark for Auditing {LLM} Judges of Multi-Episode Drama},
  author        = {Zhang, Hui and Su, Yibo},
  year          = {2026},
  eprint        = {2611.09938},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.09938}
}
```

The code is available under the MIT License. The benchmark data and prompt templates are available under CC BY 4.0. See [LICENSE](LICENSE).

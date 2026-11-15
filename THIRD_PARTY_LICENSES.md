# Third-party licences

Nothing in this table is stored in this repository. Datasets and weights are downloaded by each
person under the terms below. **NC = non-commercial: research use only.**

## Models

| Model | Use here | Licence |
|---|---|---|
| Laya (Convai Innovations, ModernBERT-large) — English 512 and `typed-decisions` checkpoints | Classifier (window test used both) | Apache 2.0 |
| ModernBERT-large (`answerdotai/ModernBERT-large`) | Tokenizer for token counts (`calc.py`) | Apache 2.0 |
| Qwen3.5-9B (and 4B / 27B) | LLM assessor, summaries | Apache 2.0 |
| gpt-oss-safeguard-20B / 120B | Runner-up assessor; possible teacher | Apache 2.0 |
| Qwen3Guard-Gen-4B (tested); Gen-8B / Stream (candidates) | Second opinion; output guard | Apache 2.0 |
| MindGuard-8B / 4B | Candidate assessor (not tested yet) | **CC BY-NC-SA 4.0 (NC)** |
| nope-edge-mini (`nopenet/nope-edge-mini`) | Quick check of a peer-suggested model (`nope_ctl.py`, J1) | MIT |
| MentalBERT | Candidate classifier base | **CC BY-NC (NC)** |

## Datasets

| Dataset | Use here | Licence |
|---|---|---|
| MindGuard test set | Evaluation | **CC BY-NC-SA (NC)** |
| CRADLE-Dialogue (`SungJoo/Cradle-Dialogue`) | Evaluation | **NC.** No licence on the Hugging Face card; our notes record both CC BY-NC and CC BY-NC-SA from the paper. Re-check before any training use. |
| Reddit C-SSRS (Gaur et al. 2019, Zenodo 2667859) | Candidate training data | CC BY 4.0 |

Other candidate datasets and their licence status are listed in
[docs/research/brainstorm.md](docs/research/brainstorm.md) (dataset tables). Add a row here
**before** any new dataset or model is used.

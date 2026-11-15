# Crisis Detection Classifier

University research project (Northeastern University, Applied AI). We are building the
**detection side** of a support chatbot: a system that reads a conversation and flags messages
that may signal risk (self-harm, harm to others, abuse and similar) so that a **human** can review
them. A separate team builds the chatbot itself and calls our system.

> **Research prototype. Not for clinical or production use.** It does not replace a trained
> human reviewer. See [Limitations](#limitations).

## Current plan (draft, not final)

```
every message ──► small classifier (Laya, ModernBERT-large 421M)   fast, ~50 ms
                        │ flags something / trigger fires
                        ▼
                 LLM assessor (Qwen3.5-9B + our written policy)     ~2 s, quotes evidence
                        │
                        ▼
                 evidence log ──► levels L1 list / L2 notify / L3 urgent ──► human reviewer
```

Full reasoning, every option considered, and measurements are in
[docs/research/brainstorm.md](docs/research/brainstorm.md) (decision register D01–D15 in §0).

## Repository layout

| Path | What's there |
|---|---|
| `docs/research/` | Brainstorm, proposals and comparisons gathered so far |
| `docs/guides/` | How we work (team repo plan) |
| `docs/experiments/` | Notes on the experiments |
| `docs/meetings/` | Meeting notes |
| `docs/handoff/` | Short notes on where each branch stands |
| `docs/assets/` | Images and original files (each ≤ 10 MB) |
| `experiments/` | Scripts for the tests run so far (no data or results) |

## Rules

- **Never commit** datasets, model weights, real conversations, experiment outputs that contain
  conversation text, or secrets (`.env`, tokens). `.gitignore` blocks the common cases.
- Every change goes through a branch and a pull request; nobody pushes straight to `main`.
- Decisions are added to, never deleted: rejected options stay in the docs with the reason.

## Limitations

1. **Licences.** Several datasets and models we use (CRADLE, MindGuard, MentalBERT) are
   non-commercial. Anything trained on them is a research result only, not usable in a commercial
   product without retraining on licence-clean data. See
   [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
2. **Estimates are marked.** Numbers we did not measure are labelled as estimates, with their basis.
3. **Simulated data.** Evaluation data is synthetic or derived from public posts; no real users have
   been tested.
4. **Hardware.** Measurements so far are from one 24 GB laptop, one request at a time — not a load test.
5. **Not clinically validated.** The assessment policy has not been reviewed by clinicians.

## License

Code: [MIT](LICENSE). Documentation: CC BY 4.0. Third-party data and models keep their own licences.

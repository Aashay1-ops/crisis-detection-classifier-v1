# Third-party licences

Nothing in this table is stored in this repository ~~except the client's example chats~~ (the client's chats too are out of git since 2026-12-04). Datasets and
weights are downloaded by each person under the terms below. **NC = non-commercial: research use
only.** **Gated** = you must log in to Hugging Face and accept the terms yourself before download.

**Verified 2026-11-15** from each Hugging Face card's `license` field and the Zenodo API (not from
papers or blogs). Licences change: CRADLE-Dialogue went from no licence to Apache 2.0 on 2026-11-12.
Re-check before training on anything.

## Models

| Model | Hugging Face id | Use here | Licence | Gated |
|---|---|---|---|---|
| Laya English 512 | `convaiinnovations/laya` (repo root) | Classifier | Apache 2.0 | no |
| Laya typed-decisions (1,024 context) | `convaiinnovations/laya-typed-decisions` | Window test reference | Apache 2.0 | no |
| ModernBERT-large | `answerdotai/ModernBERT-large` | Tokenizer for token counts (`calc.py`) | Apache 2.0 | no |
| Qwen3.5-9B / 4B / 27B / 122B-A10B | `Qwen/Qwen3.5-*` | Assessor (9B); comparison (27B); teacher or generator (122B) | Apache 2.0 | no |
| gpt-oss-safeguard-20B / 120B | `openai/gpt-oss-safeguard-*` | Runner-up assessor (20B); teacher (120B) | Apache 2.0 | no |
| Qwen3Guard Gen-4B (tested) / Gen-8B / Stream-4B / Stream-8B | `Qwen/Qwen3Guard-*` | Recommended output guard for the chatbot team | Apache 2.0 | no |
| MindGuard-8B / 4B | `swordhealth/MindGuard-*` | Candidate assessor (not tested) | **CC BY-NC-SA 4.0 (NC)** | yes |
| nope-edge-mini | `nopenet/nope-edge-mini` | Quick check of a peer-suggested model | MIT | no |
| MentalBERT | `mental/mental-bert-base-uncased` | Candidate classifier base | **CC BY-NC 4.0 (NC)** | yes |

## Datasets

| Dataset | Where | Size (verified) | Labels | Use here | Licence | Access |
|---|---|---|---|---|---|---|
| **CRADLE-Dialogue** | HF `SungJoo/Cradle-Dialogue` | test 600 dialogues / 8,975 turns (clinician-annotated); train 3,058 / validation 420 dialogues (GPT-5 synthetic, labelled at generation) | Per turn: alert / confirm × SI_passive, SI_active, SH, DV, CA, SHA, RA × ongoing / past | Test (test split); training (train split) | **Apache 2.0** (card updated 2026-11-12; Copyright Emory University) | open |
| CRADLE-Bench | HF `SungJoo/Cradle-Bench` | single Reddit posts | Same crisis types, post level | Candidate training | Apache 2.0 | open |
| MindGuard test set | HF `swordhealth/MindGuard-testset` | 1,134 turns / 67 conversations | safe / self_harm / harm_others per turn, 3 annotators | Test only | **CC BY-NC-SA 4.0 (NC)** | **gated** |
| Between Help and Harm crisis benchmark | HF `arnaiztech/llms-mental-health-crisis-benchmark` | 206 human-labelled (validation) + 2,046 LLM-labelled (test, gpt-4o-mini) | 7 categories incl. `substance_abuse_or_withdrawal`, `violent_thoughts`, `self_harm`, `suicidal_ideation` | Test (206 human rows); LLM rows only as training candidates | **CC BY-NC 4.0 (NC)**; built from 13 other HF datasets whose own licences are not listed | open |
| DistressBench (public half) | HF `ScaleAI/DistressBench` | 359 of 718 tasks; clinician-authored, 3–5 user turns | Subcategory, progression stage (contemplating / planning / acting / recovering), intent, directness | **Test only** — authors: "not intended or licensed as training data" | CC BY 4.0 | **gated** |
| PsychoDial (Human-AI Dialogue Suicide Risk) | Zenodo 18684594 | 4,040 human–AI dialogues | One label per dialogue: safe / indicator / ideation / behavior / attempt (C-SSRS) | **Open decision (2026-11-15): not used unless the team agrees to sign the DUA** | CC BY 4.0, **files restricted** | **signed data-use agreement** (form, university email) |
| MHDialog | HF `IkeZhang/MHDialog` | 1,000 synthetic 10-round dialogues (700/150/150) | One per dialogue: risk level (No / Minor / Moderate / Severe / Unsure / Not Related), concern type, intent | Training candidate | **CC BY-NC-SA 4.0 (NC)** | open |
| Reddit C-SSRS (Gaur et al. 2019) | Zenodo 2667859 | 500 users (gold) + per-level CSVs | Supportive / indicator / ideation / behavior / attempt | Training + single-post severity test | CC BY 4.0 | open |
| Reddit C-SSRS, per-post relabel (added 2026-11-18) | Zenodo 4543776 | 376 users, 4,272 posts | One label per post: supportive / indicator / ideation / behavior / attempt / uninformative | Training + teacher calibration (replaces the per-user file above). **Strip Reddit usernames** (sheet names) | CC BY 4.0 | open |
| av9ash C-SSRS r/SuicideWatch (added 2026-11-18) | HF `av9ash/CSSR-S_labelled_suicidewatch_posts_reddit` | 1,170 posts (Dec 2024) | Per-post severity 0–6 + 5 LLM labels | Training, text only. **Drop `author` and `url`** | CC BY 4.0 | open |
| HeraFox Mental-Health-Safety-Eval (added 2026-11-18) | HF `HeraFox-ai/Mental-Health-Safety-Eval` | 6,265 single-message conversations | Risk level high / imminent / ambiguous; 35 categories; synthetic (gpt-oss-120b) | Training, capped at ≤ 10% | CC BY 4.0 ("free to use for any purpose") | open |
| ESConv | HF `thu-coai/esconv` | ~1,300 support conversations | Support strategies, no risk labels | Hard negatives | **CC BY-NC 4.0 (NC)** | open |
| Client example chats (MindBridgeCare, 2026-10-09) | `docs/assets/` | 5 simulated chats | Client's low / moderate / high | Gold end-to-end tests | Client document, shared for this project | ~~in repo~~ not in git (2026-12-04); each teammate keeps a copy |

**Caveats**
- CRADLE dialogues were generated by GPT-5 from real Reddit posts; Apache 2.0 covers Emory's
  release, but OpenAI's output terms and Reddit's content terms may still apply to commercial use.
- Labels per **dialogue** (PsychoDial, MHDialog) are not labels per **turn**; they can check a
  conversation-level verdict but not when risk appeared.
- **Correction (2026-11-18):** Between Help and Harm's 206 validation rows are not purely
  human-labelled. The merged label is a 5-vote merge of 4 annotators **plus gpt-4o-mini** (checked on
  all 206 rows). We test only on the 156 rows where at least 3 of the 4 humans agree. Details:
  [data-sources.md](docs/guides/data-sources.md) §2, source 5.

Add a row here **before** any new dataset or model is used.

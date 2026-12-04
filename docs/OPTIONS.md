# Configuration reference (configs/default.yaml; override with --profile, --variant, --set key=value)
Show the resolved config: `python -m src.config --profile gtx950 --variant afhe_text_rich`. Every run stores it (manifest + result JSON) and the ablation matrix shows what differs between variants.
Quote list values in Git Bash: `--set "plm.text_fields=[title,description]"`.

| group | option | default | effect |
|---|---|---|---|
| data | user_sample_pct, max_users, max_lines, kcore, max_seq_len, cold_item_frac | 100, 50000, null, 5, 50, 0.05 | dataset size / protocol (re-run preprocess+split after changing) |
| segments | few_max, tail_max, mid_max | 5, 20, 100 | item segment thresholds (re-run split) |
| plm | name | all-MiniLM-L6-v2 | any sentence-transformers model (e.g. all-mpnet-base-v2, BAAI/bge-small-en-v1.5); dim is detected automatically |
| plm | text_fields | [title, categories, store] | any subset/order of title, categories, store, main_category, features, description, details |
| plm | max_chars (default + per field), labels, prefix, max_seq_length, normalize, batch_size, tag | 300/600/600/300, false, "", 128, false, 128, null | text length caps, "field: " labels, model prefix (e.g. "passage: " for e5), token limit, L2-normalise output |
| model | emb_dim, d_f, mamba_layers, gcn_layers, dropout, collab_dropout, gate_hidden | 64, 64, 2, 3, 0.2, 0.3, 64 | sizes / regularisation |
| model | use, fusion, pair_term, sem_in_seq, gate_feats | [L,M,G], adaptive, true, false, true | evidence streams, adaptive/fixed/equal fusion, design switches |
| train | epochs, batch_size, lr, n_neg, neg_mode, patience, clip, weight_decay | 50, 256, 1e-3, 100, stratified, 5, 5.0, 0 | optimisation |
| hw | device, threads, gpu_mem_fraction, amp, accum_steps, grad_ckpt, eval_batch_size | auto, 0, null, false, 1, false, 512 | hardware (see HARDWARE.md and profiles) |
| eval | k, n_neg_eval, seeds | 10, 100, [1,2,3] | evaluation |
| report | pairs, margin, n_boot | 4 pairs, 0.005, 1000 | pairs compared in REPORT.md, non-inferiority margin |

Embeddings are cached per (model, text options): `sem_<model>_<fields>_<hash>.npy` + `.json` (token statistics, truncation %, examples) in the profile's proc folder. `sweep` creates missing ones for `afhe*` variants automatically.
Outputs per profile: `results/<profile>/` with `<run>.json` (metrics, history, manifest), `manifests/`, `logs/`, CSVs, PNGs and **`REPORT.md`** (`python -m src.eval.final_report`).

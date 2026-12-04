# IS405 — Reference evidence and submission checklist

Reference run: 4 December 2026, first completed matched-host run saved in `D:\Nam4\Bigdata\IS405-results`. The CSV files in this supplement are transcribed from the actual Local PC Agent reads of the saved CSVs. The screenshots are an independent, later demonstration, not timing evidence for the reference run.

| Dataset | Reference application | Serial/Spark prediction SHA-256 | Successful tasks (executor 0/1) |
|---|---|---|---|
| ML-100K | app-20261204145828-0000 | fb2c86e392457f2f14506e9cb178e2b045741d0f347644ad73614f0a494feaa8 | 60 / 60 |
| ML-1M | app-20261204145900-0001 | 94cf6da55ac4a56fade254049fe598902088e7c4c5a4a1eb9f1259adc8a2c958 | 60 / 60 |

Both raw input hashes matched across serial and Spark. Actual master spark://127.0.0.1:7077; Spark 3.5.3, Python 3.11.18, Linux WSL2, 8 partitions, 2 workers (2 cores/2 GB each), each executor 1 GB. Raw row counts, valid row counts, deduplicated row counts and eligible interactions were identical on both engines. Both algorithms ranked on full training catalog. No statistical significance or multi-host speedup is claimed. `status.txt` read on the user's PC: COMPLETE: Spark parity and two-executor evidence verified.

## What to submit

1. `course_paper.pdf` (review author names; add MSSVs if required).
2. The original IS405 project repository plus this supplement's updated `course_paper.tex`, README, runbook and figures. Keep the original `main.tex` as historical research, not the course paper.
3. The entire original `D:\Nam4\Bigdata\IS405-results` folder, especially four raw JSONs, CSVs, status.txt, cluster logs, events. The original raw logs are not duplicated in this downloadable supplement. Preserve the reference run and do not replace it with the later demo.
4. `screenshots/` — eight extracted original PNGs and the unaltered source DOCX. Optional supporting evidence.
5. Check the historical DSASR CSV version with the original experimenter. The root CSVs are used descriptively and not represented as newly verified or trained in Spark.

## Progress update suggestion (BDR1106_BAOCAO)

- ND1: 100% reported; retain the original literature-review claim as team-reported, not independently audited.
- ND2: 100% reported; add distributed Popularity/Markov design and matched-engine protocol.
- ND3: completed for the required two MovieLens inputs; Amazon Beauty remains historical, optional Spark ETL not revalidated.
- ND4: course benchmark complete: verified serial/cluster parity and two executors. Historical DSASR provenance remains pending.
- ND5: paper, figures and docs updated; submission packaging, author confirmation and team sign-off pending. Do not mark all work 100% until those are resolved.

The shared progress sheet has not been edited by this supplement.

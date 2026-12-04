# IS405 — Sequential Recommendation on Apache Spark

Course project: Big Data. Existing research: DSASR with context-aware negative sampling (CANS) and log-bucket temporal attention. The course-specific experiment adds a distributed first-order item-transition recommender and popularity baseline, with a serial implementation of exactly the same algorithms for correctness and runtime comparison. Neural-model results are historical outputs, not Spark training results.

## Quick start (Windows using Ubuntu/WSL; Docker not required)

See `COURSE_RUNBOOK.md` for setup and commands. Use Python 3.10–3.12, Java 11 or 17, PySpark 3.5.3. The course benchmark uses only the Python standard library and PySpark (Spark runs on the JVM). For a quick serial run from the project root:

```bash
python src/course_benchmark.py --dataset ml100k --engine serial --output results/serial_ml100k.json
```

For Spark on one machine (parallel threads):

```bash
python src/course_benchmark.py --dataset ml100k --engine spark --master 'local[4]' --output results/spark4_ml100k.json
```

For a standalone Spark cluster (two worker processes, optionally on separate hosts with shared data access): see the runbook. Use the same input and split for all comparisons.

## Repository layout

- `dataset/`, `src/ml-100k/`, `src/ml-1m/`: existing datasets.
## Dataset Availability

The raw datasets are not redistributed in this review version due to licensing restrictions.

Download the datasets from their official sources:

- MovieLens 100K: https://grouplens.org/datasets/movielens/100k/
- MovieLens 1M: https://grouplens.org/datasets/movielens/1m/

After extraction, place the files in the following locations:

- `src/ml-100k/u.data`
- `src/ml-1m/ratings.dat`

The benchmark code, aggregated experimental results and research paper are included in this repository. Amazon Beauty is retained as part of the historical DSASR investigation, but its raw dataset is not required for reproducing the distributed course benchmark.

## Review Status

This branch is a preliminary version prepared for instructor feedback before the final course submission.

- [Research Paper (PDF)](course_paper.pdf)
- [Experimental Results](results/course_metrics.csv)
- [Runtime Comparison](results/course_runtime.csv)
- [Reproduction Guide](COURSE_RUNBOOK.md)
- [Results Audit](RESULTS_AUDIT.md)
- `src/course_benchmark.py`: new course experiment: serial and Spark mining, deterministic chronological holdout, full training-catalog ranking, evaluation and runtime.
- `src/spark_etl_pipeline.py`: original optional Spark/Parquet pipeline (corrected training-only context counts). Its old benchmark is not the course benchmark.
- `src/DSASR*.ipynb`, `src/*statistical*.py`, `src/*sensitivity*.py`: existing neural experiments.
- `dsasr_extension2*_results.csv`: historical model results (root copies agree with original manuscript; provenance requires confirmation).
- `main.tex`: original neural-model manuscript; `course_paper.tex`: course-oriented paper with verified reference results.
- `results/`: benchmark JSON; `src/summarize_course.py` generates comparison CSV and LaTeX tables.
- `docker-compose.yml`, `docker/`: optional original Docker cluster; not needed for WSL setup.

## Scope and reproducibility

The course benchmark uses MovieLens 100K and 1M, same chronological split and ranking rules in both engines, and reports HR/NDCG/MRR@10, stage and end-to-end runtimes, and matching prediction digests. It does not claim distributed DSASR training. Amazon Beauty and DSASR C1–C4 are retained as existing research evidence, not required to repeat for the distributed benchmark. See `COURSE_RUNBOOK.md` for acceptance criteria, limitations and final paper generation.

## Verified reference results (4 December 2026)

The first completed matched-host run saved in `D:\Nam4\Bigdata\IS405-results` is the authoritative timing source. Both datasets matched serial and Spark prediction hashes; each non-driver executor completed 60 tasks per dataset. Spark work time was 18.655 s (100K) and 25.138 s (1M), versus serial 0.341 s and 4.194 s. The screenshots show a later demonstration; do not mix its timing with the reference results. The complete original JSON/event logs remain in the Windows results folder; copy them separately for submission.

The project path on the tested machine is `~/IS405-course/IS405-course`. Use port 4050 for live Spark Application UI if ngrok occupies 4040. Completed applications can be replayed using Spark History Server on 18080. The standalone master and workers use WSL loopback, so SSH forwarding may be needed from Windows. See COURSE_RUNBOOK.md.

This submission supplement includes the executable course benchmark, two MovieLens inputs, updated paper source and figures, archived reference CSV tables and screenshot evidence. Keep the original neural-model repository separately; the neural notebooks and checkpoints are not duplicated here. The original DSASR outputs have not been rerun.

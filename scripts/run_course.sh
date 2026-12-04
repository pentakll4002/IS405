#!/usr/bin/env bash
# Local standalone cluster: independent master and 2 worker JVMs on this WSL host.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
source .venv/bin/activate
export PYSPARK_PYTHON="$ROOT/.venv/bin/python"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_LOCAL_HOSTNAME=localhost
SPARK_CLASS="$(python -c 'import pathlib,pyspark; print(pathlib.Path(pyspark.__file__).parent / "bin/spark-class")')"
mkdir -p results/cluster_logs results/events
# Avoid attaching to existing or unrelated processes/ports.
python - <<'PY'
import socket
for port in (7077,8080,8081,8082):
    with socket.socket() as s:
        try:s.bind(('127.0.0.1',port))
        except OSError:raise SystemExit(f'Port {port} already in use; stop previous Spark cluster or other service.')
PY
pids=()
cleanup() { for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done; wait || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$SPARK_CLASS" org.apache.spark.deploy.master.Master --host 127.0.0.1 --port 7077 --webui-port 8080 > results/cluster_logs/master.log 2>&1 & pids+=("$!")
for i in 1 2; do
  mkdir -p "results/worker$i"
  "$SPARK_CLASS" org.apache.spark.deploy.worker.Worker --host 127.0.0.1 --port 0 --webui-port "$((8080+i))" --cores 2 --memory 2g --work-dir "$ROOT/results/worker$i" spark://127.0.0.1:7077 > "results/cluster_logs/worker$i.log" 2>&1 & pids+=("$!")
done
python - <<'PY'
import json,time,urllib.request,pathlib
for _ in range(90):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8080/json/',timeout=2) as r: d=json.load(r)
        if sum(w.get('state')=='ALIVE' for w in d.get('workers',[]))>=2:
            pathlib.Path('results/cluster_logs/master_workers.json').write_text(json.dumps(d,indent=2)); print('Two workers registered. Spark Master: http://localhost:8080'); break
    except (OSError,ValueError): pass
    time.sleep(1)
else: raise SystemExit('Cluster did not start; inspect results/cluster_logs/*.log')
PY
for ds in ml100k ml1m; do
  python src/course_benchmark.py --dataset "$ds" --engine serial --output "results/serial_$ds.json" | tee "results/cluster_logs/serial_$ds.log"
  python src/course_benchmark.py --dataset "$ds" --engine spark --master spark://127.0.0.1:7077 --output "results/cluster_$ds.json" | tee "results/cluster_logs/cluster_$ds.log"
done
python src/summarize_course.py
cat results/status.txt
if command -v latexmk >/dev/null; then latexmk -pdf -interaction=nonstopmode -halt-on-error course_paper.tex; fi
# Retain master UI for evidence only when requested; processes stop when script exits.
if [[ "${1:-}" == "--keep-ui" ]]; then read -r -p 'Capture Master UI at localhost:8080, then press Enter to stop cluster. '; fi

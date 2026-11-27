# One-command launcher for DSASR 2-Worker Apache Spark Cluster on Docker
param(
    [Parameter(Position = 0)]
    [ValidateSet("up", "etl", "benchmark", "notebook", "down", "status", "logs")]
    [string]$Action = "up",

    [ValidateSet("all", "ml100k", "ml1m", "beauty")]
    [string]$Dataset = "all"
)

$ErrorActionPreference = "Continue"

function Test-DockerRunning {
    try {
        docker info *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

if (-not (Test-DockerRunning)) {
    Write-Host "[ERROR] Docker Desktop is not running. Please start Docker Desktop first, then re-run this command." -ForegroundColor Red
    exit 1
}

switch ($Action) {
    "up" {
        Write-Host "==> Building and starting 2-Worker Spark Cluster (Master + 2 Workers + JupyterLab)..." -ForegroundColor Cyan
        docker compose up -d --build
        Write-Host ""
        Write-Host "Cluster is UP! Access Web UIs:" -ForegroundColor Green
        Write-Host "  - JupyterLab (Notebook):  http://localhost:8888/lab/tree/DSASR_Spark_Distributed_ETL.ipynb"
        Write-Host "  - Spark Master Web UI:    http://localhost:8080  (verify 2 Alive Workers)"
        Write-Host "  - Spark Worker 1 UI:      http://localhost:8081"
        Write-Host "  - Spark Worker 2 UI:      http://localhost:8082"
        Write-Host "  - Spark Application UI:   http://localhost:4040  (active while Spark job runs)"
        Write-Host ""
        Write-Host "Next step (optional CLI ETL):  .\run_spark_cluster.ps1 etl" -ForegroundColor Yellow
    }
    "etl" {
        Write-Host "==> Submitting Distributed Spark ETL job to spark://spark-master:7077 (dataset=$Dataset)..." -ForegroundColor Cyan
        docker exec dsasr-spark-notebook spark-submit `
            --master spark://spark-master:7077 `
            --conf spark.driver.host=spark-notebook `
            --conf spark.driver.bindAddress=0.0.0.0 `
            /workspace/src/spark_etl_pipeline.py --dataset $Dataset --partitions 8
    }
    "benchmark" {
        Write-Host "==> Running Pandas vs. 2-Worker Spark Benchmark on ML-100K, ML-1M, Amazon Beauty..." -ForegroundColor Cyan
        docker exec dsasr-spark-notebook spark-submit `
            --master spark://spark-master:7077 `
            --conf spark.driver.host=spark-notebook `
            --conf spark.driver.bindAddress=0.0.0.0 `
            /workspace/src/spark_etl_pipeline.py --benchmark --partitions 8
    }
    "notebook" {
        Write-Host "==> Executing DSASR_Spark_Distributed_ETL.ipynb headlessly on 2-Worker Spark Cluster..." -ForegroundColor Cyan
        docker exec dsasr-spark-notebook jupyter nbconvert --to notebook --execute --inplace /workspace/src/DSASR_Spark_Distributed_ETL.ipynb
    }
    "status" {
        docker compose ps
    }
    "logs" {
        docker compose logs -f --tail=50
    }
    "down" {
        Write-Host "==> Stopping and removing DSASR Spark Cluster..." -ForegroundColor Yellow
        docker compose down
    }
}

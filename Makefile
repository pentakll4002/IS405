.PHONY: up etl benchmark notebook down status logs

up:
	docker compose up -d --build
	@echo "JupyterLab: http://localhost:8888/lab/tree/DSASR_Spark_Distributed_ETL.ipynb"
	@echo "Spark Master UI: http://localhost:8080 | Worker 1: 8081 | Worker 2: 8082 | App UI: 4040"

etl:
	docker exec -it dsasr-spark-notebook spark-submit \
		--master spark://spark-master:7077 \
		--conf spark.driver.host=spark-notebook \
		--conf spark.driver.bindAddress=0.0.0.0 \
		/workspace/src/spark_etl_pipeline.py --dataset all --partitions 8

benchmark:
	docker exec -it dsasr-spark-notebook spark-submit \
		--master spark://spark-master:7077 \
		--conf spark.driver.host=spark-notebook \
		--conf spark.driver.bindAddress=0.0.0.0 \
		/workspace/src/spark_etl_pipeline.py --benchmark --partitions 8

notebook:
	docker exec -it dsasr-spark-notebook jupyter nbconvert --to notebook --execute --inplace /workspace/src/DSASR_Spark_Distributed_ETL.ipynb

status:
	docker compose ps

logs:
	docker compose logs -f --tail=50

down:
	docker compose down

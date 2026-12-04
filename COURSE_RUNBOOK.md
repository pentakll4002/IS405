# Hướng dẫn chạy đồ án IS405 (Windows + WSL 2, không Docker)

## 1. Mục tiêu và tình trạng

Yêu cầu A2.1 được chuyển thành bài toán dự đoán item tiếp theo, tiền xử lý chuỗi trên Spark, khai thác tần suất phổ biến và chuyển tiếp Markov phân tán, so sánh với bản Python tuần tự. Nghiên cứu DSASR/CANS/Temporal Attention cũ được giữ nguyên dưới dạng thực nghiệm bổ sung. Không gọi PyTorch training là distributed training. Không so sánh trực tiếp metric full-catalog của bài mới với metric sampled 100 candidates của DSASR.

Đã chạy Python tuần tự cả hai dataset, 5 unit tests thành công, kiểm tra cú pháp Python và bash. Chưa chạy được Spark trong môi trường tạo file vì PySpark không có sẵn và pip không lấy được package. Đã kiểm tra máy người dùng qua Local PC Agent: Ubuntu WSL 2, Java 11 đã có; Python mặc định Ubuntu 3.14.4, PySpark chưa có. Chưa sửa file hay cài thêm package trên máy người dùng. Bản paper là draft, chờ số liệu Spark thực tế và tên tác giả.

## 2. Giải nén và setup (làm một lần)

1. Tải ZIP đã chỉnh sửa, giải nén vào `D:\AI-Workspace` trên Windows. ZIP có thư mục `IS405-course`.
2. Mở **Ubuntu** từ Start Menu (không phải PowerShell). Khuyến nghị copy sang filesystem Linux để giảm overhead truy cập `/mnt/d` và tránh venv trên NTFS:

```bash
cp -a /mnt/d/AI-Workspace/IS405-course ~/IS405-course
cd ~/IS405-course
java -version
```

Nếu đã có thư mục đích, chọn tên khác hoặc giữ bản cũ trước khi copy. Nếu giải nén ở nơi khác, sửa đường dẫn tương ứng. Không cần cài Java mới nếu Java 11 vẫn hoạt động.

3. Cài uv (chỉ nếu chưa có trên Ubuntu, không nhầm uv của Windows):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
bash scripts/setup_wsl.sh
```

Script tạo Python 3.11 và `.venv` riêng, cài PySpark 3.5.3 (cần internet và có thể tải vài trăm MB). Không sửa Python hệ thống. Nếu `curl` chưa cài, `sudo apt update && sudo apt install -y curl` rồi thử lại. Nếu không muốn dùng uv, dùng bất kỳ Python 3.11 Linux hiện có để tạo `.venv`, cài `requirements-course.txt` bằng pip.

## 3. Chạy test nhỏ (nên làm)

```bash
source .venv/bin/activate
python -m unittest discover -s src -p test_course_benchmark.py -v
python src/course_benchmark.py --dataset ml100k --engine spark --master 'local[4]' --output results/local4_ml100k.json
```

Local mode chỉ là xử lý song song trên một JVM, **không** dùng làm bằng chứng hai worker. Nếu test Spark lỗi, lưu toàn bộ lỗi và gửi lại; không bỏ qua rồi ghi thành công vào paper.

## 4. Chạy thực nghiệm chính (một lệnh)

```bash
bash scripts/run_course.sh --keep-ui
```

Script tạo một Spark Master và hai Worker độc lập trên cùng WSL host, mỗi worker 2 cores và 2 GB memory (executor 1 GB), chờ đủ hai worker, chạy serial + Spark trên từng dataset, kiểm tra prediction digest, số dòng và metric giống nhau, kiểm tra event log có task hoàn thành trên ít nhất hai non-driver executor, sinh CSV và LaTeX table. Master ở `http://localhost:8080`; worker 1/2 ở `http://localhost:8081`, `http://localhost:8082`; application UI `http://localhost:4050` trong khi job đang chạy nếu đặt `export PYSPARK_SUBMIT_ARGS="--conf spark.ui.port=4050 pyspark-shell"` trước khi chạy (tránh ngrok 4040). Chụp màn hình Master/Executors/Stages để đưa vào demo nếu cần. Script dừng các process do nó khởi động khi thoát; tùy chọn --keep-ui giữ Master đến lúc nhấn Enter.

Nếu các cổng đã bị dùng, script dừng trước khi khởi động cluster; kiểm tra dịch vụ đang chiếm cổng, không kill process không rõ. Nếu thiếu tài nguyên, giảm số worker cores hoặc chạy khi không có tác vụ nặng; ghi lại cấu hình thật. Chỉ dùng trên máy phát triển, không mở cổng Spark ra Internet.

## 5. Kết quả ở đâu?

- `results/status.txt`: COMPLETE chỉ khi hai dataset đều có kết quả Spark standalone và khớp serial, có ít nhất hai executor chạy task.
- `results/course_metrics.csv`: HR/NDCG/MRR@10 của Popularity và Markov.
- `results/course_runtime.csv`: thời gian work (tiền xử lý + mining + ranking/evaluation), wall (gồm startup/stop Spark), speedup = serial work / Spark work. Dấu trống nghĩa là chưa chạy.
- `results/serial_ml100k.json`, `results/cluster_ml100k.json` và tương tự `ml1m`: dữ liệu đo, cấu hình, SHA-256 input/prediction, stage time, executor tasks.
- `results/reference_serial_*.json`: kết quả tham chiếu đã chạy trên máy tạo file; **không** dùng runtime này để tính speedup với máy bạn.
- `results/cluster_logs/`: log của master, worker, và từng lần chạy, snapshot trạng thái master.
- `results/events/`: Spark event logs (có bằng chứng executor).
- `results/course_tables.tex`: bảng LaTeX tự sinh. `course_paper.tex`: paper hướng A2.1. Nếu đã có latexmk thì script tự build PDF; nếu chưa, upload `course_paper.tex`, thư mục `figures/` và `results/course_tables.tex` (giữ đúng thư mục) lên Overleaf và chọn main file `course_paper.tex`, hoặc gửi lại results để hoàn thiện.

Tại Ubuntu, mở thư mục kết quả trong Windows Explorer bằng:

```bash
explorer.exe "$(wslpath -w "$PWD/results")"
```

Hoặc truy cập `\\wsl.localhost\Ubuntu\home\<username>\IS405-course\results` từ File Explorer.

## 6. Điều kiện nộp bài

- `status.txt` báo COMPLETE; kiểm tra Master UI có 2 worker ALIVE và log ghi có task ở 2 executor.
- Đọc CSV thời gian, thêm nhận xét thực tế vào paper. Speedup có thể <1 do overhead Spark; không sửa số để làm đẹp. Chỉ một lần chạy mỗi cấu hình nên không tuyên bố kết quả thời gian ổn định. Nếu muốn chắc hơn, lặp nguyên script và lưu riêng từng thư mục kết quả trước khi chạy lại, báo cáo median, không trộn hai máy.
- Điền chính xác tên, MSSV và email hai tác giả vào course_paper.tex. Không giữ tên giả trong main.tex cũ. Xác nhận với bạn cùng nhóm về CSV DSASR chính thức; nếu chưa xác nhận, giữ chú thích historical/unverified hoặc bỏ bảng DSASR khỏi báo cáo nộp, không tuyên bố đã tái lập hoặc có ý nghĩa thống kê.
- Compile PDF, kiểm tra paper và cập nhật sheet tiến độ khi thực nghiệm thật hoàn tất.
- Nộp paper, source code, requirements, README, JSON/CSV/log/screenshot; nộp hoặc cung cấp nguồn tải dữ liệu theo yêu cầu thầy. Không cần nộp `.venv`, `results/worker*` hay notebook lỗi từ các phiên bản cũ.

## 7. Giải thích thuật toán để bảo vệ

Popularity: đếm số lần item xuất hiện trong phần train của tất cả người dùng. Markov: đếm số lần cặp item liên tiếp (a,b) xuất hiện trong train; C(a,b)/sum_b C(a,b) là xác suất ước lượng chuyển tiếp. Với item gần nhất của người dùng (validation đã quan sát ở thời điểm test), ưu tiên các item có count chuyển tiếp cao, tie-break bằng độ phổ biến train và ID; bổ sung bằng popular items khi chưa đủ 10; loại mọi item đã thấy. Chỉ dùng train để fit, không dùng validation/test để đếm. Holdout theo từng user không đảm bảo global chronological split, nên nêu hạn chế.

Spark dùng `groupByKey` để tạo lịch sử theo user, `reduceByKey` để cộng count song song, join phân tán theo last item, broadcast danh mục phổ biến và scoring trên executor. Chỉ collect danh mục phổ biến và các kết quả top-K mỗi user về driver để đánh giá/kiểm chứng digest. Không collect bảng transition đầy đủ. Đây là thuật toán khai thác phân tán thật, không phải chỉ ETL. Hạn chế: dữ liệu MovieLens vừa phải, 2 worker trên một máy vật lý, broadcast catalog và collect top-K giới hạn khả năng mở rộng, chưa thử multi-host.

## 8. Những gì không phải làm lại

Không cần Docker/Hadoop/HDFS, website, GPU, train lại mọi DSASR notebook, tuning/sensitivity mới hay benchmark Amazon Beauty để đáp ứng tối thiểu bốn tiêu chí A2.1. Nếu giảng viên yêu cầu *chính DSASR phải chạy phân tán* thay vì bổ sung distributed algorithm, cần thống nhất lại hướng với bạn cùng nhóm và giảng viên; bản này không triển khai distributed neural training. Pipeline Spark ETL cũ được sửa CANS chỉ fit trên train và weekday/weekend UTC, nhưng vẫn là tùy chọn chưa chạy lại; tuyệt đối không dùng benchmark cũ so sánh không cùng workload.

## 9. Xem lại ứng dụng sau khi chạy xong (đã kiểm chứng ngày 04/12/2026)

Trong Ubuntu, mở History Server bằng lệnh sau nếu chưa hoạt động:

```bash
cd ~/IS405-course/IS405-course
export SPARK_LOCAL_IP=127.0.0.1
export SPARK_HISTORY_OPTS="-Dspark.history.fs.logDirectory=file:$PWD/results/events"
~/spark/bin/spark-class org.apache.spark.deploy.history.HistoryServer
```

Trong Windows PowerShell, dùng SSH forwarding nếu localhost WSL không tự chuyển tiếp. Dùng IP hiện tại từ `wsl hostname -I` (IP có thể thay đổi), tên tài khoản Ubuntu của bạn, không cần ngrok cho Spark UI.

```powershell
ssh -N -L 18080:127.0.0.1:18080 andanglan@172.21.26.185
```

Mở http://127.0.0.1:18080 để xem History Server, chọn application đã hoàn thành. Cổng 4050 chỉ hoạt động trong lúc ứng dụng chạy. Giữ terminal SSH mở. Dừng History Server khi không sử dụng.

Kết quả tham chiếu của paper: D:\Nam4\Bigdata\IS405-results. Không ghi đè thư mục này bằng kết quả chạy demo. Ảnh trong screenshots/ minh họa lần chạy sau.

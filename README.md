# ASUNA-text

[Báo cáo: tìm ảnh bằng mô tả](slides/index.html). Mở file HTML bằng trình duyệt từ bản repo có `data/raw_images/`; không cần backend. Dùng ←/→ để chuyển trang, N xem ghi chú và nguồn, F toàn màn hình.

Tìm frame video yoga bằng **văn bản tiếng Việt hoặc tiếng Anh** trên cùng bộ dữ liệu của [ASUNA](https://github.com/BaryuH/ASUNA). Chỉ hỗ trợ truy vấn text; kho tìm kiếm là 50 ảnh `data/raw_images/db/`, không phải 10 ảnh `query/`.

**Môn:** CS336 · **Đề tài:** Tìm frame hướng dẫn yoga bằng câu mô tả tư thế.

| Thành viên | MSSV |
|---|---|
| Phạm Nguyễn Gia Huy | 24520690 |
| Nguyễn Khánh Vi | 24521987 |

Nhu cầu: người tập nhớ hình dáng một tư thế nhưng không biết tên, ví dụ “đứng một chân, chân còn lại đặt vào mặt trong chân trụ”, và muốn tìm frame cùng video hướng dẫn. Danh sách thành viên lấy theo README ASUNA; việc đăng ký nhóm HT2 không được thực hiện bởi mã nguồn này.

## Cách tìm kiếm

Ba backbone và **năm phương pháp** được so sánh:

- **PE-Core bigG-14-448** và **SigLIP 2 Giant-Opt/16-384** mã hóa trực tiếp ảnh `db/` và câu truy vấn vào không gian ảnh–text của từng model, rồi xếp hạng bằng cosine; không cần caption.
- **BM25** tìm từ khóa trên 50 caption BLIP, không nạp encoder. Dùng k1 = 1.5, b = 0.75; không stemming hoặc loại stopword; hòa điểm theo ID ảnh.
- **BGE-M3** mã hóa query và chính 50 caption đó, rồi xếp hạng bằng cosine. Caption tiếng Anh do `Salesforce/blip-image-captioning-base` sinh từ ảnh, không dùng nhãn tư thế hay đáp án.
- **Fusion** kết hợp thứ hạng BGE-M3 và BM25 trên cùng caption bằng RRF, k = 60, trọng số bằng nhau. BM25 chỉ góp hạng khi điểm dương; không chỉnh trọng số theo nhãn đánh giá.

Caption do model sinh có thể thiếu chi tiết hoặc sai tư thế; cần kiểm tra chất lượng trước khi dùng để kết luận. Điểm RRF không phải xác suất. Các model được nạp lần lượt theo phương pháp đang chọn để tránh giữ đồng thời các model lớn trong RAM.

## Dữ liệu và bản quyền

`data/frames_plan.csv`, `sources.csv`, `ground_truth.csv` và `collect_frames.py` được sao chép từ ASUNA. Kế hoạch gồm 50 ảnh kho và 10 ảnh query để đánh giá bài toán gốc; ASUNA-text chỉ tìm trong 50 ảnh kho.

### Validation queries

`data/validation_queries.csv` có 10 câu tiếng Anh, ban đầu được viết sau khi quan sát ảnh query ASUNA. Giữ nguyên câu và corpus khi so sánh cả năm phương pháp:

- **Nhãn text dùng cho báo cáo mới:** [`data/text_ground_truth.csv`](data/text_ground_truth.csv) lấy từ một lượt gán nhãn tự động theo nội dung ảnh, không dùng thứ hạng tìm kiếm. [`data/text_relevance_audit.csv`](data/text_relevance_audit.csv) ghi đủ 500 cặp câu–ảnh, quyết định đúng/sai, cờ mơ hồ và lý do. Một câu có thể có ít hoặc nhiều hơn 5 ảnh đúng; Q03/Q04 có mô tả chồng lấn.
- **Nhãn tư thế kế thừa:** giữ nguyên `data/ground_truth.csv`, 5 ảnh mỗi câu, để đối chiếu với lần chạy cũ. Không ghi đè đáp án ASUNA.

Đây **không phải nhãn do người gán hoặc bộ test chưa từng xem**: bộ câu đã được benchmark trước đó. Nhãn text và hash dữ liệu được khóa trước lần chạy mới trong `results/protocol.json`, nhưng không thể gọi là đăng ký trước cho toàn bộ quá trình. Cần người rà lại cặp mơ hồ trước khi coi là gold standard. Chi tiết: [`results/relevance_review.md`](results/relevance_review.md).

Ảnh, clip và âm thanh từ YouTube không được đưa lên GitHub do bản quyền và quyền riêng tư; xem `data/sources.csv` để biết nguồn và giấy phép từng frame. Chỉ công bố metadata và mã nguồn không có nghĩa là được phép tái phân phối ảnh. Chạy ứng dụng local sau khi đã thu thập, hoặc cấp quyền dùng dữ liệu trước khi triển khai công khai.

### Lấy lại cùng bộ ảnh

Cần Python 3.10+, FFmpeg trong `PATH`, kết nối Internet và có thể cần Deno cho yt-dlp. Chạy từ thư mục gốc:

```bash
python -m pip install yt-dlp pillow
python data/collect_frames.py --preserve-metadata
```

Script dùng cùng `frames_plan.csv` và tải đoạn quanh các mốc thời gian như ASUNA, tạo `data/raw_images/db/`, `data/raw_images/query/`, `data/clips/` và `data/audio/`. `--preserve-metadata` không ghi đè bộ nguồn và đáp án đã khóa. Nếu một video không thể tải, script báo lỗi; sửa nguyên nhân rồi chạy lại. Xem thêm [data/README.md](data/README.md).

## Kết quả benchmark

Luật đánh giá: 10 câu text, tìm chính xác trên 50 ảnh DB; lưu 50 thứ hạng để tính MRR và xuất top 5 để báo cáo. **Hit@5** đếm câu có ít nhất một ảnh đúng trong top 5. Kết quả dưới đây dùng **nhãn text đã rà soát**, không phải nhãn tư thế gốc.

| Chỉ số | PE-Core bigG | SigLIP 2 Giant | BM25 + BLIP | BGE-M3 + BLIP | BGE-M3 + BM25 RRF |
|---|---:|---:|---:|---:|---:|
| **Hit@5** | **8/10** | 3/10 | 7/10 | 7/10 | 7/10 |
| Top-1 đúng | **6/10** | 0/10 | 1/10 | 1/10 | 2/10 |
| Precision@5 | **0.420** | 0.080 | 0.160 | 0.140 | 0.180 |
| Macro Recall@5 | **0.468** | 0.077 | 0.213 | 0.151 | 0.217 |
| MRR@50 | **0.708** | 0.169 | 0.369 | 0.337 | 0.411 |
| Median API CPU (s) | 3.426 | 0.875 | 0.046 | 0.801 | 0.719 |

Precision@5 là trung bình số ảnh đúng / 5; Recall@5 là trung bình số ảnh đúng / tổng ảnh phù hợp mỗi câu. Hai chỉ số **không còn bằng nhau** vì số ảnh đúng khác nhau giữa các câu.

### Nhận xét chính

1. **PE-Core tốt nhất trong lần chạy này**, nhưng vẫn trượt Q03 và Q09 theo nhãn text. Ở Q07, 4/5 ảnh đúng; ở Q10, 5/5 ảnh đúng.
2. **Semantic trên caption không mặc nhiên thắng từ khóa.** BM25, BGE-M3 và fusion đều đạt Hit@5 7/10; BM25 có Precision@5 cao hơn BGE-M3. Caption của P01_04 chỉ là “a woman doing yoga in a room”, bỏ mất hình học tư thế mà Q01 yêu cầu.
3. **Fusion không cải thiện Hit@5 trong cách chấm text này**, nhưng tăng MRR từ 0.337 của BGE-M3 lên 0.411. Với Q09, BM25 và fusion đưa P09_03 lên hạng 1, PE-Core chưa có ảnh đúng trong top 5.
4. **SigLIP 2 thấp hơn PE-Core trên đúng tập nhỏ này.** Chưa đủ bằng chứng kết luận model kém hơn nói chung hoặc xác định nguyên nhân chỉ từ thứ hạng.
5. **Ca khó Q03:** cả năm phương pháp không có ảnh đúng trong top 5, kể cả sau khi chấp nhận mô tả chồng lấn với Q04. PE-Core có ảnh đúng đầu tiên ở hạng 6.

Để không đánh đồng thay đổi nhãn với thay đổi model, cùng thứ hạng được chấm lại bằng nhãn tư thế gốc: Hit@5 lần lượt là **9/10, 4/10, 7/10, 6/10, 7/10** theo thứ tự năm cột. Chi tiết và cả hai cách chấm: [`results/results.md`](results/results.md).

Tất cả truy vấn chạy qua API CPU server dùng chung (Xeon E5-2690, giới hạn service 2 CPU). Mỗi phương pháp có một lượt warm-up riêng, sau đó đo 10 câu; median không gồm warm-up. Warm-up PE-Core mất 113.524 s, SigLIP 2 mất 35.226 s, nên cần nạp model trước demo. Index ảnh được tạo trước trên Kaggle T4; server chỉ mã hóa text. Không dùng thời gian này để kết luận tốc độ phần cứng tổng quát.

### Chất liệu báo cáo

- [`results/comparison_5_methods.csv`](results/comparison_5_methods.csv): 10 câu, ID phù hợp và **5 cột top 5**.
- [`results/benchmark.json`](results/benchmark.json): đủ 50 thứ hạng, điểm và thời gian của 50 lượt query; [`results/top5.csv`](results/top5.csv), [`results/summary.csv`](results/summary.csv), [`results/per_query.csv`](results/per_query.csv) cho bảng tính.
- [`results/report_vi.md`](results/report_vi.md): bản thảo báo cáo tiếng Việt; [`results/demo_5_minutes.md`](results/demo_5_minutes.md): kịch bản demo và câu hỏi kỹ thuật.
- [`results/report.html`](results/report.html): gallery top 5 có đánh dấu ảnh đúng; mở local cùng thư mục `data/raw_images/`. Hình minh họa tại `results/vis/` chỉ dùng local/ZIP, không đưa lên GitHub.
- [`results/protocol.json`](results/protocol.json), [`results/environment.json`](results/environment.json): hash đầu vào và môi trường; `results/serving_source/` lưu đúng mã server của lần đo, tách khỏi thay đổi giao diện/API đang diễn ra.

## Usage

Cần Python 3.10+ và Node **không bắt buộc**. Tạo môi trường ảo và cài dependencies từ thư mục gốc:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Chuẩn bị model và dữ liệu sau khi đã có 50 ảnh trong `data/raw_images/db/`:

```bash
# Tạo 50 caption bằng BLIP; mặc định CPU.
python scripts/generate_captions.py --device cpu

# Tải BGE-M3 vào cache Hugging Face của tài khoản chạy server.
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', device='cpu')"

# Tạo index ảnh riêng cho từng model. Mỗi lệnh có thể tải nhiều GB model.
python -m backend.build_index --model pe-core
python -m backend.build_index --model siglip2

# Mã hóa sẵn 10 câu validation; dùng từng process để giải phóng RAM giữa các model.
python -m backend.prepare_queries --method pe-core
python -m backend.prepare_queries --method siglip2
python -m backend.prepare_queries --method bge-m3
```

Mỗi caption ghi ID, model và SHA-256 của ảnh; index ảnh cũng ghi model và hash. Khi ảnh thay đổi, tạo lại caption và các index. `RETRIEVAL_DEVICE` mặc định là `cpu`; có thể đặt `cuda` nếu PyTorch trong môi trường cài bản CUDA tương thích. BLIP dùng `--device cuda` riêng. Các model lớn cần nhiều RAM/VRAM và dung lượng đĩa; không chạy đồng thời nếu máy không đủ tài nguyên.

Mở <http://127.0.0.1:8000/> để dùng FE; chính tiến trình FastAPI ở trên phục vụ cả FE và BE, không cần bật một Node server khác. Chọn một hoặc nhiều phương pháp rồi bấm Search; BM25 không cần tải model. `/api/health` báo model đang nạp và caption có sẵn cho BM25; `/docs` là tài liệu API. Server dùng cache Hugging Face của tài khoản chạy nó. Câu tiếng Anh là phạm vi benchmark; chưa có đánh giá tiếng Việt.

Trong FE, chọn **Q01–Q10** để xem nguyên câu tiếng Anh từ `data/validation_queries.csv`, chọn phương pháp rồi bấm Search. FE gửi ID, phương pháp và `limit` đến `POST /api/search/indexed`; backend tra câu tương ứng và xếp hạng 50 ảnh `db/`. Mỗi phương pháp hiển thị tối đa 10 kết quả; điểm giữa các phương pháp không cùng thang đo. Bấm ảnh để xem caption, nguồn hoặc chi tiết điểm.

Các lệnh `prepare_queries` ở trên ghi vector thật xuống `data/indexes/`; BGE-M3 chuẩn bị cả vector của 50 caption để dùng chung với fusion. Với 10 câu có sẵn, cả năm phương pháp đều không cần nạp encoder khi search, kể cả sau khi restart. Nếu đổi câu validation, chuẩn bị lại vector cho các model; nếu đổi caption, chuẩn bị lại BGE-M3. Không lấy thứ hạng từ báo cáo benchmark, không dùng ground truth để search. Với **câu tùy ý**, dùng `POST /api/search` như ví dụ bên dưới: câu mới vẫn có thể cần mã hóa trên CPU.

Chọn **Dataset Gallery** để xem toàn bộ ảnh theo tư thế, lọc All / Database / Query và mở ảnh lớn cùng ID, split và tên tư thế. Gallery đọc metadata từ `data/sources.csv` qua `GET /api/dataset`, không tải model tìm kiếm; ảnh query được phục vụ từ `data/raw_images/query/`. Quay lại Search vẫn giữ truy vấn và kết quả hiện tại.
Trên desktop (viewport từ 1024 × 600), Gallery chia đều các category theo chiều cao màn hình để xem toàn bộ dataset không cần cuộn; bấm thumbnail để xem ảnh lớn. Màn hình nhỏ vẫn dùng bố cục cuộn để giữ ảnh dễ xem.

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"tree pose","limit":5,"method":"fusion"}'
```

Kết quả search chỉ lấy từ `data/raw_images/db/`, không tìm trong ảnh query. Metadata tư thế/kênh chỉ để hiển thị, không đưa vào BGE-M3/BM25. Gallery có thể hiển thị ảnh query làm tham chiếu nhưng không đưa chúng vào kho search. Mặc định bind localhost, không có xác thực hoặc giới hạn lưu lượng: chỉ công bố qua reverse proxy có HTTPS và kiểm soát truy cập, sau khi xác nhận quyền sử dụng ảnh.

### FE local, backend trên server qua ngrok

Trên máy triển khai, dùng `~/ASUNA/BE/backend-switch text`. Lệnh này tắt ASUNA ảnh và AIC_BE trước khi bật ASUNA-text tại `127.0.0.1:8000`. Không tự chạy thêm Uvicorn trên 8010. Kiểm tra bằng `~/ASUNA/BE/backend-switch status`; `asuna`, `aic` và `off` lần lượt chuyển sang ASUNA ảnh, AIC hoặc tắt hết.

Trên máy cá nhân, lấy credential của relay một lần và chạy trong PowerShell từ thư mục `ASUNA-text`:

```powershell
New-Item -Force -ItemType Directory "$HOME/.config/asuna" | Out-Null
scp user@server.example.com:.config/asuna/relay.auth "$HOME/.config/asuna/relay.auth"
.\.venv\Scripts\python.exe scripts\local_fe.py --upstream https://your-endpoint.example.com
```

Mở <http://127.0.0.1:8020/>. Relay phục vụ `frontend/` từ máy cá nhân và gửi request đến backend qua HTTPS ngrok. Credential Basic Auth chỉ nằm trong relay, không phải ngrok token, không đưa vào JavaScript hay repo. Không cần SSH tunnel. Benchmark **trên server** dùng `http://127.0.0.1:8000`; qua relay từ máy cá nhân thì truyền `--base-url http://127.0.0.1:8020`. Cấu hình systemd và tạo credential nằm trong mục 5.5 của `ASUNA/README.md`.

Media được phục vụ riêng với API: `/images/db/…` và `/images/query/…` đọc trực tiếp từ `data/raw_images/` trên máy chạy FE/relay, không tải ảnh qua ngrok. Nếu dataset ở nơi khác, thêm `--image-root PATH` khi chạy `scripts/local_fe.py`; thư mục phải chứa `db/` và `query/`. Restart relay sau khi cập nhật. Ảnh thiếu trả 404 local, không fallback sang BE. FE dùng cùng media URL cho thumbnail và preview; mặc định cùng origin FE, có thể đổi thẻ `<meta name="media-base-url" content="/">` trong `frontend/index.html` thành origin của media host riêng. Backend tiếp tục trả URL `/images/…`, không gửi bytes ảnh trong kết quả search.

Với API câu tùy ý, backend giữ một encoder lớn tại một thời điểm. Đổi model có thể chậm trên CPU; điều này không áp dụng cho 10 câu đã chuẩn bị dùng trong FE.

### Tạo index PE-Core và SigLIP 2 trên Kaggle

`kaggle/pe_core_index.py` và `kaggle/siglip2_index.py` chạy trên Kaggle với GPU và Internet, đọc dữ liệu được giải nén từ một Kaggle Dataset **private**, rồi lần lượt tạo `pe-core.npz` và `siglip2.npz` trong output của notebook **private**. Dataset chứa `backend/`, `data/sources.csv` và 50 ảnh `data/raw_images/db/` tương ứng. Không đưa token vào notebook, dataset, Git hoặc output. Sau khi tải index về `data/indexes/` trên server, API tự kiểm tra model, ID và SHA-256 của từng ảnh trước khi dùng.

Tạo index ảnh trên GPU không tạo embedding của câu mô tả. Dùng `prepare_queries` cho demo Q01–Q10; với câu tùy ý, backend vẫn phải mã hóa text bằng model tương ứng.

### Chạy lại đánh giá và đóng gói

Giữ BE chạy ở terminal thứ nhất. Với nhãn đã được rà soát và model/index đã chuẩn bị, ở terminal thứ hai:

```bash
# Tạo một thư mục kết quả mới; không ghi đè protocol đã khóa.
python scripts/benchmark.py freeze --output results_recheck
python scripts/benchmark.py run --output results_recheck --base-url http://127.0.0.1:8000

# Đóng gói kết quả chuẩn results/, mã nguồn, nguồn ảnh, 50 ảnh DB,
# 10 ảnh query tham chiếu và index nhỏ; không đóng gói model cache/token.
python scripts/package_submission.py
```

ZIP mặc định là `../ASUNA-text-submission.zip`. `SUBMISSION_MANIFEST.json` lưu hash từng file; script đọc lại ZIP để kiểm tra CRC và SHA-256. Model weights không nằm trong ZIP: BM25 chạy ngay với caption, các phương pháp neural cần tải model theo Usage. `results_recheck/` là lượt chạy khác, không tự thay thế bộ kết quả báo cáo đã khóa.

## Kiểm tra

```bash
python -m pytest tests -q
```

Bộ test retrieval dùng encoder xác định để kiểm tra công thức và hợp đồng mà không tải model. Chạy tìm kiếm thật cần model và dữ liệu; không coi test giả lập là benchmark chất lượng semantic.

## Giấy phép

Mã nguồn theo [MIT](LICENSE); giấy phép ảnh/video của bên thứ ba được ghi riêng trong `data/sources.csv` và không được cấp lại bởi giấy phép mã nguồn này.

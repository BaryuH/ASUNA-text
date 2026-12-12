# Khôi phục bộ ảnh ASUNA-text

ASUNA-text dùng cùng 60 khung hình với [ASUNA](https://github.com/BaryuH/ASUNA): 50 ảnh trong `data/raw_images/db/` là kho tìm kiếm; 10 ảnh trong `data/raw_images/query/` là ảnh tham chiếu cho 10 câu ở [`data/validation_queries.csv`](data/validation_queries.csv). Git đã có câu truy vấn, caption, nhãn và index; phần cần lấy riêng là ảnh. Chạy các lệnh sau từ thư mục gốc **ASUNA-text**.

## Cách 1 — Đã có ảnh của ASUNA

Nếu đã có bộ ảnh gốc được phép sử dụng, chép hai thư mục `db/` và `query/` sang `data/raw_images/`. Không chép đè cả `data/`: caption, nhãn text và index của ASUNA-text khác với ASUNA. Ví dụ hai repo nằm cạnh nhau, đích chưa có `raw_images/`:

```powershell
Copy-Item -Recurse ../ASUNA/data/raw_images data/raw_images
```

Trên macOS/Linux: `cp -R ../ASUNA/data/raw_images data/raw_images`. Không cần clip, âm thanh, FFmpeg hoặc model để dùng bản ảnh này với slide. Chuyển đến bước kiểm tra bên dưới.

## Cách 2 — Cắt lại ảnh từ video nguồn

Cần Python 3.10+, Internet, FFmpeg và FFprobe trong `PATH`. Trên Windows có thể cài bằng `winget install --id Gyan.FFmpeg -e`, trên macOS dùng `brew install ffmpeg`. Mở terminal mới sau khi cài.

```bash
python -m pip install yt-dlp pillow
ffmpeg -version
ffprobe -version
python data/collect_frames.py --check-only
python data/collect_frames.py --preserve-metadata --sheet
```

- `--check-only` đọc [`data/frames_plan.csv`](data/frames_plan.csv), không tải video. Kiểm tra đầu ra có `50/50` ảnh kho, `10/10` ảnh tham chiếu và không có cảnh báo trùng video.
- Lệnh cuối tải đoạn từ 10 giây trước đến 10 giây sau mốc đã ghi (ngắn hơn nếu sát đầu video), rồi cắt JPEG tại mốc đó. `--preserve-metadata` giữ nguyên `sources.csv` và `ground_truth.csv`; `--sheet` tạo ảnh ghép để kiểm tra tư thế trong `data/checks/`. Clip và âm thanh (nếu có) nằm ở `data/clips/` và `data/audio/`.
- Nếu một video lỗi, script liệt kê ID và kết thúc với mã lỗi. Kiểm tra URL, quyền truy cập và mốc thời gian; nếu yt-dlp báo thiếu JavaScript runtime, cài Deno. Chạy lại cùng lệnh sau khi khắc phục: các mục đã có cả JPEG và clip được bỏ qua. Không thay một video khác vào cùng ID khi đối chiếu benchmark cũ.

## Kiểm tra bộ ảnh

Lệnh sau kiểm tra danh sách ID của **cả hai thư mục** theo kế hoạch, rồi so SHA-256 của **50 ảnh kho** với [`results/protocol.json`](results/protocol.json) của lần đo. Chỉ cần Python, không cần tải model:

```bash
python -c "
import csv, hashlib, json
from pathlib import Path

root = Path('data/raw_images')
with Path('data/frames_plan.csv').open(encoding='utf-8-sig', newline='') as f:
    expected = {root / r['split'] / (r['image_id'] + '.jpg') for r in csv.DictReader(f)}
actual = set(root.glob('db/*.jpg')) | set(root.glob('query/*.jpg'))
hashes = json.loads(Path('results/protocol.json').read_text(encoding='utf-8'))['sha256']
bad = [p for p in sorted(expected & actual) if p.parent.name == 'db'
       and hashlib.sha256(p.read_bytes()).hexdigest() != hashes[p.as_posix()]]
for label, files in [('Thieu', expected - actual), ('Du', actual - expected), ('Sai SHA-256', bad)]:
    print(label, sorted(map(str, files)))
raise SystemExit(int(actual != expected or bool(bad)))
"
```

Cả ba danh sách phải rỗng. Protocol không lưu hash của 10 ảnh tham chiếu; với các ảnh đó, lệnh chỉ kiểm tra tên file. Nếu ảnh tải lại đúng mốc nhưng khác hash (ví dụ luồng video đã được mã hóa lại), dùng bản JPEG gốc để tái lập lần đo. Nếu chủ đích dùng bộ ảnh mới, tạo lại caption và index theo [README](README.md), lưu kết quả đánh giá riêng; không sửa hash của lần đo cũ.

Nguồn, kênh, mốc cắt và giấy phép từng ảnh ở [`data/sources.csv`](data/sources.csv). Không đưa ảnh, clip hoặc âm thanh lên GitHub.
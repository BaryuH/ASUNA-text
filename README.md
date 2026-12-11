# ASUNA-text

Tìm frame video yoga bằng **văn bản tiếng Việt hoặc tiếng Anh** trên cùng bộ dữ liệu của [ASUNA](https://github.com/BaryuH/ASUNA). Chỉ hỗ trợ truy vấn text; kho tìm kiếm là 50 ảnh `data/raw_images/db/`, không phải 10 ảnh `query/`.

## Cách tìm kiếm

Mỗi ảnh kho có một tài liệu được tạo từ metadata thật trong `data/sources.csv`: tên tư thế song ngữ, mã ảnh, kênh, góc quay và ghi chú. Không có caption tự sinh và không nhận diện nội dung ảnh. Vì vậy hệ thống không thể tìm đáng tin cậy những đặc điểm hình ảnh không được mô tả trong metadata.

- **Semantic:** mã hóa câu truy vấn và metadata bằng `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, so cosine trên CPU.
- **BM25:** đối sánh từ khóa giữa truy vấn và cùng metadata, chuẩn hóa chữ hoa/thường và dấu tiếng Việt.
- **Fusion:** Reciprocal Rank Fusion (RRF, k = 60) kết hợp thứ hạng; BM25 không góp hạng cho tài liệu có điểm từ khóa bằng 0. Điểm RRF là điểm hợp nhất thứ hạng, không phải xác suất.

Semantic ở đây là **text-to-text trên metadata**, không phải embedding ảnh–chữ CLIP. Những frame cùng metadata có thể cùng điểm; thứ tự hòa được giữ ổn định theo corpus. Lần tìm kiếm đầu tải model từ Hugging Face và tạo embedding metadata trong bộ nhớ; những lần sau tái sử dụng trong tiến trình. Các embedding này không thay thế các embedding ảnh của ASUNA.

## Dữ liệu và bản quyền

`data/frames_plan.csv`, `sources.csv`, `ground_truth.csv` và `collect_frames.py` được sao chép từ ASUNA. Kế hoạch gồm 50 ảnh kho và 10 ảnh query để đánh giá bài toán gốc; ASUNA-text chỉ tìm trong 50 ảnh kho. `ground_truth.csv` của ASUNA gắn nhãn **ảnh query**, không phải bộ ground truth cho các câu text, nên không dùng để khẳng định chất lượng text search.

Ảnh, clip và âm thanh từ YouTube không được đưa lên GitHub do bản quyền và quyền riêng tư; xem `data/sources.csv` để biết nguồn và giấy phép từng frame. Chỉ công bố metadata và mã nguồn không có nghĩa là được phép tái phân phối ảnh. Chạy ứng dụng local sau khi đã thu thập, hoặc cấp quyền dùng dữ liệu trước khi triển khai công khai.

### Lấy lại cùng bộ ảnh

Cần Python 3.11+, FFmpeg trong `PATH`, kết nối Internet và có thể cần Deno cho yt-dlp. Chạy từ thư mục gốc:

```bash
python -m pip install yt-dlp pillow
python data/collect_frames.py --preserve-metadata
```

Script dùng cùng `frames_plan.csv` và tải đoạn quanh các mốc thời gian như ASUNA, tạo `data/raw_images/db/`, `data/raw_images/query/`, `data/clips/` và `data/audio/`. `--preserve-metadata` không ghi đè bộ nguồn và đáp án đã khóa. Nếu một video không thể tải, script báo lỗi; sửa nguyên nhân rồi chạy lại. Xem thêm [data/README.md](data/README.md).

## Usage

Cần Python 3.11+ và Node **không bắt buộc**. Tạo môi trường ảo và cài dependencies từ thư mục gốc:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Mở <http://127.0.0.1:8000/> để nhập câu như `tư thế cái cây` hoặc `warrior pose`. FE và API dùng chung server; `/api/health` là trạng thái quá trình và `/docs` là tài liệu API. Lần tìm kiếm đầu cần Internet để tải model; các lần sau dùng cache Hugging Face. Không cần tải hay tạo lại các embedding ảnh PE-Core/DINOv2.

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"tree pose","limit":5}'
```

Kết quả gồm ID, ảnh, nguồn video và điểm/thứ hạng của từng nhánh. Ảnh được phục vụ từ `data/raw_images/db/`; thiếu ảnh thì cần thu thập lại, không được thay bằng ảnh mẫu. Dịch vụ mặc định chỉ bind localhost và không có xác thực hoặc giới hạn lưu lượng: cần bảo vệ API và xác nhận quyền ảnh trước khi đưa lên Internet.

## Kiểm tra

```bash
python -m pytest tests -q
```

Bộ test retrieval dùng encoder xác định để kiểm tra công thức và hợp đồng mà không tải model. Chạy tìm kiếm thật cần model và dữ liệu; không coi test giả lập là benchmark chất lượng semantic.

## Giấy phép

Mã nguồn theo [MIT](LICENSE); giấy phép ảnh/video của bên thứ ba được ghi riêng trong `data/sources.csv` và không được cấp lại bởi giấy phép mã nguồn này.

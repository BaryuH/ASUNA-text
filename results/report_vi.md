# ASUNA-text — Tìm frame hướng dẫn yoga bằng câu mô tả

**Môn:** CS336. **Thành viên:** Phạm Nguyễn Gia Huy (24520690), Nguyễn Khánh Vi (24521987), lấy theo README ASUNA; đối chiếu lại đăng ký nhóm HT2 khi nộp.

## 1. Nhu cầu thực tế và phạm vi

Người tập nhớ hình dáng tư thế nhưng không biết tên: “đứng một chân, chân kia đặt vào mặt trong chân trụ”. Hệ thống nhận một câu, trả về 5 frame cùng nguồn video để người dùng tìm nội dung hướng dẫn. Đây là truy hồi hình ảnh, không phải chấm tư thế đúng/sai hay tư vấn y khoa.

Kho tìm kiếm có đúng 50 frame yoga, 10 nhóm tư thế, kế thừa từ ASUNA. Nguồn video, kênh, mốc thời gian và giấy phép từng ảnh nằm trong `data/sources.csv`; ID thuộc DB là P01_01 đến P10_05. Mười ảnh Q01–Q10 chỉ là tư liệu tham chiếu để viết câu, không nằm trong kho search. Bản ZIP chứa ảnh để chạy local, nhưng không cấp lại quyền tái phân phối công khai. Không đưa ảnh hoặc contact sheet lên GitHub chỉ vì mã nguồn có giấy phép MIT.

## 2. Năm phương pháp

| Phương pháp | Ảnh/caption được biểu diễn thế nào | Chấm điểm |
|---|---|---|
| PE-Core bigG-14-448 | Mã hóa ảnh và câu bằng hai tower cùng model | Cosine |
| SigLIP 2 Giant-Opt/16-384 | Mã hóa ảnh và câu bằng hai tower cùng model | Cosine |
| BM25 | Token của caption BLIP | BM25, k1=1.5, b=0.75 |
| BGE-M3 | Embedding câu query và caption BLIP | Cosine |
| BGE-M3 + BM25 | Hai danh sách hạng trên cùng caption | RRF, k=60, trọng số bằng nhau |

PE-Core và SigLIP 2 **không phải** encoder của caption: chúng so câu với ảnh trực tiếp. BGE-M3 là encoder text, nên cần một bước BLIP biến ảnh thành caption. BM25 và BGE-M3 dùng **cùng 50 caption**, không có metadata tên tư thế, kênh hoặc ground truth làm đầu vào. Điều này tách được khác biệt từ khóa/ngữ nghĩa trên cùng thông tin, đồng thời so sánh với phương án ảnh–text không đi qua caption.

Tìm kiếm là exact search trên 50 vector, không dùng ANN hoặc vector database. Chuẩn hóa L2 trước khi tính cosine. Điểm của các backbone khác nhau không so trực tiếp với nhau. RRF cộng 1/(60+rank) của mỗi nguồn; nhánh BM25 chỉ góp điểm khi BM25 dương. Hòa điểm được giải bằng ID ảnh, không dùng nhãn. BM25 hiện không stemming hay loại stopword; đây là cấu hình cố định của baseline, không phải cấu hình tối ưu hóa sau benchmark.

Model và quy trình được chọn trước lần chạy mới; không huấn luyện hoặc chỉnh trọng số fusion theo nhãn mới. Caption, corpus và index có SHA-256 để tránh dùng nhầm ảnh/embedding.

## 3. Truy vấn và ground truth

Mười câu tiếng Anh giữ nguyên tại `data/validation_queries.csv`. Các câu mô tả hình học tư thế thay vì chép tên lớp. Trước lần chạy mới, một subagent AI xem cả 50 ảnh qua contact sheet và xem lại ảnh khó ở độ phân giải gốc, không đọc thứ hạng đã chạy. Có 500 quyết định câu–ảnh trong `data/text_relevance_audit.csv`, gồm relevance, cờ mơ hồ và lý do. Nhãn dương được xuất thành `data/text_ground_truth.csv`.

Số ảnh liên quan Q01–Q10 lần lượt là **2, 3, 10, 8, 5, 5, 5, 4, 4, 5**. Ví dụ Q03 không yêu cầu khuỷu tay gập, Q04 không yêu cầu đùi nhấc khỏi sàn: mô tả chồng lấn có thể chấp nhận ảnh ở cả nhóm Cobra và Upward-Facing Dog. Ngược lại, ảnh crop hoặc góc nhìn không cho thấy quan hệ cần thiết có thể bị đánh dấu mơ hồ và không tính đúng.

**Giới hạn phải nói rõ:** đây là một lượt gán nhãn bằng AI, chưa được người gán độc lập hoặc phân xử. Các câu đã từng được benchmark trước đó; khóa nhãn mới trước lần chạy mới không biến bộ này thành unseen test hoặc đăng ký trước từ đầu. Đáp án pose ASUNA gốc được giữ nguyên để đối chiếu, không âm thầm thay thế. Muốn có kết luận độc lập cần người kiểm tra nhãn hoặc bộ câu mới được khóa trước mọi kết quả.

`results/protocol.json` lưu thời điểm khóa, toàn bộ câu, hai bộ nhãn và hash của ảnh/caption/index/mã serving. `results/serving_source/` giữ bản mã thực sự dùng trên server của lần đo, vì giao diện/API đang có thay đổi riêng. Không sửa protocol để làm khớp một mã nguồn về sau.

## 4. Thiết lập thực nghiệm

- Index PE-Core (50×1280) và SigLIP 2 (50×1536) đã tạo trên Kaggle GPU Tesla T4. Bản SigLIP 2 GPU khớp hash corpus và có cosine tối thiểu 0.999923 với index CPU trước đó.
- Query chạy qua API thật trên CPU server Xeon E5-2690, Linux, service giới hạn 200% CPU, 4 GiB RAM và tối đa 8 GiB swap. Model được thay phiên, không nạp đồng thời tất cả model lớn. Khi search ảnh–text, chỉ nạp text tower.
- Một warm-up riêng cho mỗi phương pháp, tiếp theo 10 câu đo tuần tự; lưu đủ 50 thứ hạng/câu để tính MRR và lấy top 5 cho báo cáo. Tổng cộng 50 lượt query đo, ngoài warm-up và một câu paraphrase demo.
- Không điều chỉnh tham số dựa trên kết quả mới. Môi trường và phiên bản thư viện ở `results/environment.json`.

## 5. Kết quả

| Chỉ số | PE-Core bigG | SigLIP 2 Giant | BM25 + BLIP | BGE-M3 + BLIP | BGE-M3 + BM25 RRF |
|---|---:|---:|---:|---:|---:|
| Hit@5 | **8/10** | 3/10 | 7/10 | 7/10 | 7/10 |
| Top-1 | **6/10** | 0/10 | 1/10 | 1/10 | 2/10 |
| Precision@5 | **0.420** | 0.080 | 0.160 | 0.140 | 0.180 |
| Macro Recall@5 | **0.468** | 0.077 | 0.213 | 0.151 | 0.217 |
| MRR@50 | **0.708** | 0.169 | 0.369 | 0.337 | 0.411 |
| Median API CPU (s) | 3.426 | 0.875 | 0.046 | 0.801 | 0.719 |

Hit@5 đếm số câu có ít nhất một ảnh đúng trong 5 ảnh đầu, trên 10 câu. Precision@5 trung bình số đúng/5; macro Recall@5 trung bình số đúng/tổng ảnh phù hợp của từng câu. MRR là trung bình nghịch đảo hạng ảnh đúng đầu tiên trong 50 kết quả. Không gọi Hit@5 là Recall@5 khi mỗi câu có nhiều đáp án.

Thời gian median không gồm warm-up. Warm-up PE-Core 113.524 s, SigLIP 2 35.226 s, BGE-M3 29.630 s; BM25 không cần encoder. Đây là thời gian quan sát trên server dùng chung, không phải so sánh tốc độ phần cứng có kiểm soát. Fusion chạy sau BGE-M3 nên tái sử dụng model/caption embeddings; không kết luận fusion có chi phí khởi tạo thấp hơn BGE-M3.

Theo **nhãn pose kế thừa**, cùng thứ hạng cho Hit@5 lần lượt 9/10, 4/10, 7/10, 6/10, 7/10. Thay đổi so với bảng chính đến từ định nghĩa relevance, không phải một cải tiến model. Bảng đầy đủ nằm ở `results/results.md`; file `comparison_5_methods.csv` có câu, ID đúng và 5 cột top 5; `benchmark.json` giữ toàn bộ điểm/hạng gốc.

## 6. Phân tích các ca thật

### Làm tốt: Q07, đứng một chân

PE-Core trả P07_03, P07_05, P07_02, P07_01, P08_05: **4/5 đúng**, ảnh đầu đúng. Câu mô tả được dùng nguyên văn trong validation. Có thể mở `vis/Q07_five_methods.jpg` để đối chiếu năm phương pháp.

Một câu paraphrase chuẩn bị riêng, “A person balances on one foot with the other foot resting against the inner leg.”, được gửi API thật và cho P07_03, P07_05, P07_01, P07_02, P07_04. Đây là smoke example ngoài benchmark, không bổ sung vào số điểm chính. Bằng chứng ở `demo_live.json`; không dùng nó để hứa mọi paraphrase đều đúng.

### Chưa tốt: Q03, nâng ngực khi chân duỗi phía sau

PE-Core trả P10_04, P10_03, P05_02, P10_01, P05_03: không có ảnh đúng trong top 5, ảnh đúng đầu tiên ở hạng 6. Cả bốn phương pháp còn lại cũng trượt Hit@5 của câu này. `vis/Q03_five_methods.jpg` cho thấy đầu ra thật, không chọn ảnh minh họa thay cho đầu ra.

Các hướng giải thích cần phân biệt bằng chứng và giả thuyết: caption BLIP thực sự có thể thiếu mô tả khớp/tư thế, như P01_04 chỉ ghi “a woman doing yoga in a room”; embedding global có thể chưa nhạy với quan hệ hình học chi tiết là giả thuyết, chưa có ablation để khẳng định nguyên nhân. Tập nhỏ, góc quay và nhãn mơ hồ cũng hạn chế kết luận.

### Vì sao BM25 đôi khi thắng, đôi khi xếp sai?

Ở Q09, BM25 và fusion xếp P09_03 đúng ở hạng 1, trong khi PE-Core không có ảnh được text-review chấp nhận trong top 5. Tuy nhiên P09_03 cũng bị BM25 đưa lên đầu Q07 dù ảnh là Tam giác. Phân rã công thức BM25 ở cặp Q07/P09_03 cho đóng góp: `and` ≈1.7370, `with` ≈1.4951, `the` ≈1.2327, `a` ≈0.0598. Các từ chung hiếm tương đối trong bộ caption ngắn nhận IDF cao, không phải hệ thống đã hiểu đứng một chân. Giữ cấu hình này trong báo cáo thay vì sửa sau khi xem nhãn và báo lại như một kết quả độc lập.

Fusion không tăng Hit@5 theo nhãn text, nhưng MRR và Precision@5 tăng so với BGE-M3. Không kết luận fusion luôn hơn cả hai thành phần: Q01, BM25 có ảnh đúng hạng 2 còn fusion không có ảnh đúng trong top 5.

## 7. Kết luận và giới hạn

PE-Core đạt kết quả tốt nhất trên tập thăm dò. Khi tìm trên caption, ngữ nghĩa không mặc nhiên vượt từ khóa; chất lượng mô tả là nút thắt và Hit@5 có thể che việc nhiều ảnh đầu sai. Fusion có lợi ở một số hạng nhưng không bảo đảm thắng mọi câu.

Chưa có kiểm định thống kê, tập đánh giá lớn, nhãn người độc lập hay benchmark tiếng Việt. Hệ thống luôn xếp hạng ảnh gần nhất dù query ngoài kho; chưa có ngưỡng từ chối đáng tin. Hướng phát triển có thể thử captioning mô tả hình học chi tiết hơn, baseline bỏ stopword và reranker, nhưng phải dùng protocol mới hoặc tập validation/test tách biệt; đây **chưa phải tính năng hoặc kết quả đã triển khai**.

## 8. Chạy và demo

Xem Usage ở README; FE được chính FastAPI phục vụ, không cần Node. BM25 chạy local với caption và 50 ảnh mà không cần model weights. Neural methods cần cache model; ZIP có index nhưng không có các GB model. Chạy benchmark mới vào thư mục riêng bằng `scripts/benchmark.py freeze/run`; không ghi đè nhãn/protocol của lần báo cáo. Dùng `demo_5_minutes.md` cho trình bày và `report.html` làm gallery bằng chứng offline.

## Nguồn và bằng chứng

- Nguồn ảnh/giấy phép: `data/sources.csv`; kho gốc: https://github.com/BaryuH/ASUNA.
- PE-Core: https://huggingface.co/timm/PE-Core-bigG-14-448.
- SigLIP 2: https://huggingface.co/google/siglip2-giant-opt-patch16-384.
- BGE-M3: https://huggingface.co/BAAI/bge-m3.
- Captioner BLIP: https://huggingface.co/Salesforce/blip-image-captioning-base.
- Bằng chứng chạy: `protocol.json`, `benchmark.json`, `environment.json`, `top5.csv`, `relevance_review.md`. Các model dùng sẵn, không huấn luyện lại trong dự án.

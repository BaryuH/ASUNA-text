# Kịch bản báo cáo và demo 5 phút

## Chuẩn bị trước giờ trình bày

1. Đối chiếu hai thành viên trong README với đăng ký HT2; ZIP không thực hiện việc đăng ký.
2. Giải nén ZIP, cài requirements trong venv, bảo đảm đủ 50 ảnh DB/caption/index. Model neural phải được tải vào cache tài khoản chạy BE; không để tải hàng GB khi lên trình bày.
3. Bật BE từ repo: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`. FE cùng tiến trình tại `http://127.0.0.1:8000/`; không cần Node.
4. Nếu dùng backend server đã triển khai, giữ terminal SSH tunnel: `ssh -L 8012:127.0.0.1:8010 USER@SERVER`; mở `http://127.0.0.1:8012/`. Không đưa mật khẩu vào slide/lệnh/file.
5. Chọn PE-Core, chạy một câu trước ít nhất vài phút để text tower đã nạp. Lượt warm-up của lần đo mất 113.524 giây trên server dùng chung. BM25 không thay encoder đang nạp, nhưng chọn BGE-M3/SigLIP 2 có thể thay PE-Core ra khỏi bộ nhớ. Không chuyển qua lại cả ba model neural trong 5 phút.
6. Mở sẵn `results/results.md`, `results/report.html` và ba ảnh `results/vis/Q07_five_methods.jpg`, `Q03_five_methods.jpg`, `Q09_five_methods.jpg`. Đây là bằng chứng dự phòng, không gọi việc mở kết quả lưu là tìm kiếm trực tiếp.

## Phân bổ thời gian

| Mốc | Trình bày / thao tác |
|---|---|
| 0:00–0:30 | Nhu cầu: nhớ hình dáng tư thế, không biết tên, muốn tìm frame/video hướng dẫn. Kho 50 ảnh, không phải tìm trên toàn YouTube. |
| 0:30–1:10 | Giải thích 5 cột: PE-Core/SigLIP so text–ảnh; BM25/BGE-M3 so cùng caption BLIP; RRF gộp hai hạng caption. |
| 1:10–1:45 | 10 câu và ground truth; nhãn được AI rà trực quan trước lần chạy mới, chưa phải nhãn người hoặc unseen test. Nêu Hit@5 và bảng kết quả. |
| 1:45–2:40 | Demo câu làm tốt Q07 bằng PE-Core; mở ảnh đầu để xem nguồn. 4/5 ảnh đúng trong lần benchmark. |
| 2:40–3:30 | Demo câu hạn chế Q03, cùng PE-Core; giải thích không có ảnh đúng top 5, ảnh đúng đầu tiên hạng 6 trong lần benchmark. |
| 3:30–4:30 | Thử câu thầy thay đổi tại chỗ. Giữ PE-Core để không chờ load lại; đọc top 5 thật, không hứa trước kết quả. Có thể dùng paraphrase chuẩn bị dưới đây nếu cần minh họa cách sửa câu. |
| 4:30–5:00 | Kết luận: PE-Core tốt nhất trên tập nhỏ; caption có thể mất hình học; Hit@5 chưa nói đủ chất lượng top 1; giới hạn nhãn và server CPU. |

## Câu làm tốt: Q07

Chọn **PE-Core**, dán nguyên câu:

> A person balances upright on one leg with the other knee turned outward and the raised foot against the standing leg.

Kết quả benchmark: **P07_03, P07_05, P07_02, P07_01, P08_05**. Bốn ảnh P07 đúng, P08_05 là hai chân đứng sàn nên không đúng câu. Ảnh đầu đúng và có link video nguồn. Khi demo, ưu tiên mô tả quan hệ chân, không chỉ đọc nhãn “Tree” để giải thích.

Nếu muốn minh họa baseline từ khóa, chọn BM25 và chạy cùng câu: **P09_03, P07_01, P01_01, P08_05, P10_05**. P07_01 đúng ở hạng 2 nhưng ảnh đầu sai. Caption của P09_03 là “a woman doing a yoga pose with the words, keep your body healthy and healthy”; các từ chung `and`, `with`, `the` góp nhiều điểm BM25. Điều này giải thích vì sao Hit@5 có thể đúng trong khi ảnh đầu không đúng. BM25 không cần model nên việc chuyển tạm sang nó không loại PE-Core khỏi RAM.

## Câu hạn chế: Q03

Chọn **PE-Core**, dán nguyên câu:

> A person lies face down with the legs extended back and lifts the chest into a backbend with the hands on the floor.

Kết quả benchmark: **P10_04, P10_03, P05_02, P10_01, P05_03**; top 5 trượt hết theo nhãn text. Không đổi câu/nhãn ngay trong phần kết quả đã báo cáo để che lỗi. Mở ảnh/ảnh ghép để chỉ rõ sự khác biệt nâng ngực và gập thân xuống sàn. Cả năm phương pháp đều trượt câu này trong lần chạy; chưa có ablation để quy chắc nguyên nhân cho một thành phần.

## Câu đổi cách diễn đạt đã preflight

> A person balances on one foot with the other foot resting against the inner leg.

API PE-Core đã trả thật: **P07_03, P07_05, P07_01, P07_02, P07_04**. Bằng chứng `demo_live.json`. Đây là ví dụ chuẩn bị ngoài tập 10 câu, không cộng vào Hit@5 và không bảo đảm câu thầy tự đổi cũng đúng. Lượt preflight gồm nạp lại PE-Core mất khoảng 85.9 giây; khi model đã nạp, vẫn quan sát thời gian thật, không hứa mốc cố định.

Nếu câu thầy yêu cầu tư thế ngoài 10 lớp, giải thích hệ thống vẫn trả ảnh gần nhất; chưa có ngưỡng “không có trong kho” đáng tin. Nếu dùng tiếng Việt, nói rõ chưa có benchmark tiếng Việt, không biến kết quả tiếng Anh thành chứng cứ đa ngôn ngữ.

## Câu hỏi kỹ thuật nên chuẩn bị

- **Vì sao ba backbone mà năm phương pháp?** Ba encoder neural PE-Core/SigLIP 2/BGE-M3; BM25 không phải backbone neural; fusion là cách gộp hai hạng caption.
- **So sánh có công bằng không?** Corpus, câu, nhãn và cutoff giống nhau. BM25/BGE-M3 dùng đúng cùng caption, tách được lexical/semantic. PE-Core/SigLIP nhận ảnh thay caption, nên đó là so sánh hệ thống đầu-cuối, không phải chỉ thay similarity trên cùng biểu diễn.
- **Vì sao không dùng HNSW/vector DB?** Chỉ 50 ảnh: exact cosine đơn giản, không sai số ANN.
- **RRF có ý nghĩa gì?** Cộng nghịch đảo hạng có hằng số 60, không cộng cosine và BM25 khác thang đo. Chỉ nhánh lexical có điểm dương mới góp hạng. Điểm không phải xác suất.
- **Vì sao BM25 không thua BGE-M3 ở Hit@5?** Caption chung chung có thể mất thông tin cần tìm; ngữ nghĩa không tạo lại chi tiết ảnh đã mất. Hit@5 cũng chỉ cần một ảnh đúng, nên cần xem top 1/Precision@5/MRR và từng query.
- **Vì sao số mới khác số cũ?** Cùng ranking được chấm hai bộ relevance. Nhãn pose cũ coi 5 ảnh cùng nhóm là đúng; nhãn text xét câu cụ thể và có thể xuyên nhóm. Không nói model “tụt/tăng” do đổi nhãn.
- **Ai gán nhãn?** Một AI reviewer nhìn ảnh, không xem ranking cũ; chưa được người phân xử. Bộ câu cũ đã từng benchmark nên không phải unseen test. Đây là giới hạn phải công bố.
- **Mỗi người giải thích gì?** Gợi ý một người chuẩn bị biểu diễn, cosine, BM25/RRF; người còn lại chuẩn bị protocol, Hit@5, ca lỗi và demo. Đây là gợi ý phân chia, không phải chứng nhận ai đã làm phần nào.

## Nếu mạng/server có vấn đề

Chạy BM25 local với 50 ảnh và caption có trong ZIP, không cần GPU hay model cache. Mở gallery `report.html` để trình bày bằng chứng neural đã lưu; nói rõ đó là offline evidence. Không giả lập kết quả live hoặc chỉnh trạng thái giao diện để trông như request đã thành công. Xem README để tải model và chạy neural local trước giờ demo.

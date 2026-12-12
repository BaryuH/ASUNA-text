# Bộ dữ liệu ASUNA-text

Bài toán CS336: tìm khung hình hướng dẫn yoga phù hợp với một câu mô tả. Xem [hướng dẫn khôi phục bộ ảnh](../reproduce.md) để dùng lại ảnh của ASUNA hoặc tải từ nguồn.

- **50 ảnh tìm kiếm** (`raw_images/db/P01_01.jpg` … `P10_05.jpg`): 10 tư thế × 5 ảnh.
- **10 ảnh tham chiếu** (`raw_images/query/Q01.jpg` … `Q10.jpg`): mỗi ảnh tương ứng với một câu trong `validation_queries.csv`; không nằm trong kho tìm kiếm.
- Mọi ảnh là frame cắt từ video YouTube. Link, kênh, mốc thời gian và giấy phép ghi trong `sources.csv`.

Ảnh, clip và âm thanh không được phân phối qua GitHub.

## Nhãn đánh giá

`text_ground_truth.csv` liệt kê ảnh phù hợp với từng câu mô tả, dựa trên 500 cặp câu–ảnh trong `text_relevance_audit.csv`. `ground_truth.csv` là bộ nhãn khác, kế thừa từ ASUNA: các ảnh cùng tư thế được xem là đúng, kể cả khi động tác đổi bên. Hai bộ nhãn được chấm riêng.

| Mã | Tư thế | Dễ nhầm với |
|---|---|---|
| P01 | Chiến binh I (Warrior I) | P02 |
| P02 | Chiến binh II (Warrior II) | P01 |
| P03 | Rắn hổ mang (Cobra) | P04 |
| P04 | Chó ngửa mặt (Upward-Facing Dog) | P03 |
| P05 | Chó úp mặt (Downward-Facing Dog) | P06 |
| P06 | Tấm ván (Plank) | P05 |
| P07 | Cái cây (Tree) | P08 |
| P08 | Núi (Mountain) | P07 |
| P09 | Tam giác (Triangle) | – |
| P10 | Em bé (Child's Pose) | – |

## Quy ước

- Chỉ lấy frame lúc người tập đang giữ yên tư thế.
- Chống rò rỉ dữ liệu: 5 ảnh của mỗi tư thế lấy từ 5 video khác nhau; video truy vấn không dùng cho kho; không huấn luyện viên nào xuất hiện ở cả kho và truy vấn với cùng một tư thế.
- Tư thế Núi (P08) gồm cả hai kiểu Tadasana: tay xuôi (P08_01, P08_05) và tay giơ cao (P08_02–P08_04).
- P07_02, P08_02, P09_01 là video hoạt hình 3D (cùng nhân vật, cùng phòng, khác tư thế), giữ lại như một ca khó có chủ đích.

## Đối chiếu với ASUNA

SHA-256 của bộ nhãn theo tư thế (`ground_truth.csv`) được khóa ngày 27/11/2026:

```
980db2d25ff8e2533c5dd2fddaebe25cfa871f6a456910c964cd49739a4174ab
```

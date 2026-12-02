# Báo cáo Day 18


Mã số: 2A202603220
Link fork GitHub: https://github.com/ks1610/K5-L2-DAY18-TrinhVinhKhanh-2A202603220-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Train trên máy cá nhân chạy Windows, CPU Intel Core i7-11850H, không có GPU. Môi trường gồm Python 3.12.10, PyTorch 2.15.0+cpu và Ultralytics 8.4.214. Mỗi lượt train mất khoảng 6 đến 8 phút.

## 1. Dữ liệu và rà nhãn


> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.


Lệnh `labels` so nhãn sau khi rà với nhãn gán sẵn của YOLO26x. Tập test gồm 24 ảnh thật giữ nguyên 137 box, thêm 1, xóa 6, không chỉnh box nào. Tập train gồm 30 ảnh thật giữ nguyên 145 box, thêm 3, xóa 32, không chỉnh box nào. Phần lớn box bị xóa ở tập train là vật nhỏ hơn 12x12 px hoặc vật bị gán nhầm thành car, như cây và hòm thư.

Một trường hợp khó là ảnh `r058` trong tập train, nơi người đi bộ qua đường bị mờ. Tôi vẫn giữ box vì dáng người còn nhận ra được. Trường hợp khác là ảnh `r023` trong tập test, nơi chỉ thấy đầu một ô tô khuất sau cánh cửa. Tôi vẫn giữ box car vì phần đầu xe rõ và kích thước vật lớn hơn 12x12 px.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 47.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 60.1 | 65.7 | 54.5 | 78.3 |
| synth_only | 52.8 | 53.6 | 51.9 | 100.0 |

Trên ảnh thật, `synth_only` bỏ sót nhiều vật, với recall chỉ 35.5 trong khi precision đạt 98.0. 

Ví dụ, trong ảnh r011, model bỏ sót các nhãn người và xe. Khác biệt giữa ảnh thật và ảnh mô phỏng mà tôi nhận thấy là ảnh mô phỏng có ánh sáng đồng đều và ít vật bị che khuất hơn ảnh thật.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tất cả các lượt đều dùng 400 bước, imgsz 480, freeze 10 và seed 0.

Thu1 thêm 200 ảnh synth vào 30 ảnh thật, không augment. Giả thuyết là ảnh synth sẽ bổ sung ngữ cảnh đa dạng cho model. Kết quả AP50 thật tăng từ 60.1 lên 64.8 (+4.7), nên giữ thu1 làm mốc và thử giảm lượng synth.

Thu2 giảm synth xuống 100 ảnh. AP50 thật đạt 64.3, gần như không đổi so với thu1 (−0.5), trong khi precision giảm từ 83.0 xuống 75.7. Vì hiệu quả không khác nhiều nhưng dùng ít ảnh hơn, tôi chọn 100 ảnh synth làm nền cho các lượt augmentation.

Thu3 thêm lật ngang `fliplr` = 0.5 vào cấu hình thu2. AP50 thật tăng lên 70.2 (+5.9 so với thu2, +10.1 so với real_only), là kết quả tốt nhất. Car tăng từ 66.1 lên 69.8 và person tăng từ 62.5 lên 70.5. Trong `thu3_batch.jpg`, box vẫn khớp vật thể sau khi lật, ví dụ người cạnh xe buýt trong `train-s-01-0056.jpg`, nên lật ngang không làm sai nhãn.

Thu4 thêm `mosaic` = 1.0 vào cấu hình thu3. AP50 thật giảm xuống 65.7 (−4.5 so với thu3), recall giảm từ 60.9 xuống 55.8. Trong `thu4_batch.jpg`, mosaic thu nhỏ từng ảnh nên nhiều vật trở nên nhỏ, như người và xe trong `train-s-04-0029.jpg`. Đây có thể là nguyên nhân model bỏ sót nhiều vật hơn, cần đối chiếu với `thu4_misses.jpg` để xác nhận.



## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 60.1 | 65.7 | 54.5 | 54.3 | 80.6 | 78.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 52.8 | 53.6 | 51.9 | 35.5 | 98.0 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 70.2 | 69.8 | 70.5 | 60.9 | 82.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 64.8 | 67.1 | 62.4 | 56.5 | 83.0 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 64.3 | 66.1 | 62.5 | 56.5 | 75.7 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 65.7 | 65.1 | 66.3 | 55.8 | 77.8 | 100.0 |

Cấu hình được chọn là thu3 (30 ảnh thật, 100 ảnh synth, `fliplr` = 0.5), tăng AP50 thật 10.1 điểm so với real_only (60.1 lên 70.2).

Kết luận có giới hạn: cấu hình được chọn trên cùng 24 ảnh test nên có thể bị khớp quá mức với tập này, và mỗi lượt chỉ chạy một seed. Các lượt thu1, thu2 và thu4 chênh nhau chỉ 1 đến 6 điểm, có thể do ngẫu nhiên.

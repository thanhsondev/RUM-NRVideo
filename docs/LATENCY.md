# Đo độ trễ của Rum trên Mac

Ngày 18/12/2026, Apple M5 Pro, màn hình tích hợp ProMotion 120 Hz, SDR 1920 × 1080. Phép đo bắt đầu ở callback nhận video và kết thúc bằng thời điểm Metal báo đã trình chiếu khung gốc. p50 là trung vị. 95% số đo nằm ở mức p95 hoặc thấp hơn. Các số này chưa bao gồm độ trễ của tay cầm, máy chơi game, bộ đệm phần cứng của card hay thời gian đáp ứng của tấm nền.

## Elgato 4K X, 1080p60, âm thanh HDMI bật

| Phiên | p50 | p95 |
|---|---:|---:|
| Trước khi sửa, tắt hiệu ứng nhưng còn bộ đệm Steady Playback | 124,5–141,1 ms | Chưa ghi |
| Bản tối ưu đầu, tắt hiệu ứng | 18,7 ms | 19,1 ms |
| Bản tối ưu đầu, bật 2× với nội dung gốc 60 FPS | 18,8 ms | 19,4 ms |

Thời gian từ lúc ảnh sẵn sàng đến khi gửi Metal giảm từ 74,2 ms xuống 0,2 ms. Ở phiên tắt hiệu ứng, trung vị từ lúc nhận ảnh tới khi sẵn sàng là 0,5 ms, từ lúc gửi Metal tới khi trình chiếu là 18,0 ms. Đồng hồ audio từng chậm khoảng 31 ms. Sau đó đã chỉnh ngưỡng bù trôi âm thanh, thời điểm gửi khung nội suy và đồng bộ sau khi macOS bỏ khung. Bản ký cục bộ mới phải chờ cấp lại quyền Camera. Chưa xác nhận lại độ trễ và đồng bộ tiếng HDMI trên bản cuối.

## Bản phát hành, nguồn thử tích hợp

Đo trong cửa sổ Pro bằng **Settings → Performance details** khi hình đã ổn định. Demo không thu âm thanh. Các số là mẫu của từng phiên, có thể thay đổi theo nhịp màn hình và tải nền.

| Chế độ | Khung gốc + khung tạo thêm mỗi giây | p50 | p95 |
|---|---:|---:|---:|
| ⌘0, tín hiệu 60 FPS gốc | 60 + 0 | 22,5 ms | 23,5 ms |
| ⌘2, tín hiệu 60 FPS gốc | 60 + 0 | 22,7 ms | 23,5 ms |
| ⌘2 Fast, nội dung 30 FPS trên tín hiệu 60 Hz | 30 + 30 | 44,1 ms | 44,7 ms |

Khi bật 2× và nội dung đã đạt 60 FPS trên đường truyền 60 Hz, Rum bỏ qua nội suy. Khi nội suy thực sự hoạt động, phải có cả hai khung nguồn để tính khung giữa. Tần số trình chiếu tăng không làm tay cầm phản hồi nhanh hơn. Trong lúc vào hoặc thoát toàn màn hình có thể có khoảng ngắt ngắn. Khi macOS từ chối nhiều khung trong 0,5 giây, Rum bật đồng bộ lớp Metal cho phần còn lại của phiên. Kiểm tra mục **Sync recovery after dropped frames**.

## Cách kiểm tra lại

1. Chạy `./scripts/test-studio.sh` trong phiên macOS có giao diện. Đưa cửa sổ Rum QA lên trước và giữ hiển thị trong quá trình kiểm thử. Lần kiểm tra cuối có 57 bài kiểm thử tự động đạt, sau đó đã thử High, Fast, chia đôi hình, tắt hiệu ứng, phóng to, dừng và khởi động lại.
2. Trong Rum, chọn **Source → Demo → 1920 × 1080** và **Native 60 fps** hoặc **30 fps Content / 60 Hz Signal**. Chọn ⌘0 hoặc ⌘2, rồi **Run demo**. Để tách riêng từng phiên nên dừng và bắt đầu lại giữa các lần đo.
3. Khi đã cấp quyền Camera, dùng **Source → Capture Card → Elgato 4K X → 1920 × 1080 · 60 fps · 420v**, kiểm tra nguồn HDMI trong **Audio**. macOS dùng quyền Microphone để đọc tiếng từ card. Chỉ bật tiếng nếu cần.
4. So sánh các mục **Capture callback → presentation**, **Image ready → render submission**, **Render submission → presentation**, FPS gốc, FPS tạo thêm, FPS trình chiếu và số khung thực sự bị bỏ. Đo trong một đoạn chuyển động đều, không dùng menu tĩnh làm chuẩn 30 FPS.

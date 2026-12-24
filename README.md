# Rum - MACOS

Ứng dụng SwiftUI trên máy Mac dùng chip Apple, từ macOS 26. Rum hiển thị hình từ capture card USB hoặc cửa sổ bạn chọn, hỗ trợ xử lý bằng VideoToolbox, Metal và MetalFX.

**[Tải Rum cho Mac](https://github.com/thanhsondev/RUM-NRVideo/releases/latest)** · Rum 1.1.0 · Apple Silicon · macOS 26 trở lên · [Bản thử 1.2.0 Beta](https://github.com/thanhsondev/RUM-NRVideo/releases/tag/v1.2.0-beta.1)

Chọn bản DMG và kéo **Rum - MACOS** vào **Applications**, hoặc giải nén bản ZIP. Vào **Rum → Check for Updates…** để kiểm tra bản stable mới trên GitHub Releases. Xem [kết quả đo độ trễ](docs/LATENCY.md) và [giấy phép GPL-3.0](LICENSE).

![Giao diện Rum trên macOS](docs/assets/rum-studio.jpg)

## Bắt đầu

1. Mở `dist/Rum - MACOS.app` sau khi build. Khi chưa có card, chọn **Run demo** để thử nguồn chuyển động 30 fps trên tín hiệu 60 Hz.
2. Để thử HDMI thật, dừng demo, chọn **Source → Capture Card**, nối HDMI từ máy chơi game vào card rồi cắm USB vào Mac. Kiểm tra **Device** và **Format**. Nên bắt đầu ở 1080p60 nếu card hỗ trợ.
3. Chọn **Start capture**. macOS dùng quyền Camera cho tín hiệu hình của card. Trong **Audio**, chỉ bật âm thanh nếu cần và chọn đúng thiết bị HDMI. macOS dùng quyền Microphone cho cả âm thanh HDMI qua USB. Khi bật Capture Audio, kiểm tra **Audio → Devices & Sync Offset → Audio Input** để biết chính xác thiết bị đang được dùng. Rum không tự chuyển sang mic tích hợp khi mất card. Bản ký cục bộ có thể được macOS hỏi lại quyền sau khi cập nhật. Có thể dừng phiên trong lúc chờ hộp thoại quyền truy cập.
4. Với nguồn cửa sổ, chọn **Source → Window** rồi chọn một cửa sổ trong bộ chọn của macOS. Rum không thu âm ở chế độ này.
5. Trong **Motion**, thử 2× High rồi Fast. So sánh độ trễ và FPS với **Off**. Nếu cần tự quản lý HDR của màn hình, chọn **Display → Display HDR → Manual**.

## Card Elgato

Khi cắm HD60 X, 4K S hoặc 4K X, **Source → Video input** hiện tốc độ USB và **Quick Setup** với các chế độ mà card báo có.

| Chế độ | HD60 X | 4K S | 4K X |
| --- | --- | --- | --- |
| Console 60 | 1080p 59,94 | 1080p 59,94 | 1080p 59,94 |
| 120 Hz | Không có | 1080p120 | 1440p120 ở 10 Gbps, 1080p120 ở 5 Gbps |
| 4K | 4K30 | 4K60, card phải nén | 4K60, không nén ở 10 Gbps |

Bảng là kết quả của quy tắc chọn trên danh sách định dạng thường gặp. Card thật có thể báo khác theo firmware. Rum báo khi card chạy ở USB 2.0, khi 4K X còn ở 5 Gbps, hoặc khi định dạng vượt băng thông cáp. Lựa chọn định dạng được nhớ theo tên card và theo nội dung định dạng, nên giữ nguyên khi đổi cổng hoặc tốc độ USB. Card mới bắt đầu ở Console 60.

## Độ trễ, hình và âm thanh

- Nhấn **⌘0** hoặc chọn **Passthrough · Video Effects Off** để tắt nội suy, nâng độ phân giải, MLX-DLSS và so sánh. Âm thanh và âm lượng được giữ nguyên. **Motion → Off** chỉ tắt nội suy.
- Ở chế độ phát trực tiếp HDMI SDR, Rum giữ tối đa một khung chờ và gửi ảnh mới nhất tới Metal ngay khi sẵn sàng. Âm thanh theo mốc hình đã hiển thị. Cài đặt Steady Playback đã lưu cho nội suy không thêm độ trễ vào đường phát trực tiếp. HDR vẫn dùng nhịp đồng bộ màn hình cho chuyển đổi màu. Số đo p50/p95 tính từ khi ứng dụng nhận khung đến khi Metal báo đã hiển thị, chưa gồm máy chơi game, phần cứng thu và thời gian đáp ứng của tấm nền.
- Với game 30 fps, **⌘2** tạo khung giữa bằng luồng chuyển động 720p, còn **⌘1** ưu tiên chi tiết ở 1080p. Nội suy cần chờ khung gốc tiếp theo nên có thêm độ trễ. Tín hiệu HDMI 60 Hz có thể chỉ chứa 30 khung khác nhau mỗi giây.
- **⌘1** và **⌘2** chọn **Motion → Presentation → Low Latency**. Ở 2× SDR không nâng độ phân giải, Rum gửi khung theo thời điểm sẵn sàng và giữ nhịp giữa khung nội suy và khung gốc. Trên tín hiệu 60 Hz có đủ 60 khung gốc mỗi giây, Rum tự chuyển sang phát trực tiếp cho tới khi cần nội suy lại. Khi đó **FG +** sẽ về 0.
- Trên màn hình tích hợp từ 100 Hz, Low Latency bỏ lần chờ đồng bộ bổ sung của CAMetalLayer. Nếu thấy xé hình khi nội suy, chọn **Steady Playback** để tăng bộ đệm và bật lại đồng bộ. Màn hình ngoài vẫn dùng đồng bộ. Nếu macOS bỏ nhiều khung liên tiếp, Rum tự bật lại đồng bộ lớp hiển thị cho phiên hiện tại. Xem **Settings → Performance details → Sync recovery after dropped frames**. Cơ chế này giữ nguyên hàng đợi và không bật Steady Playback.
- **Display → Performance overlay → FPS only** thu bảng số liệu thành một dòng ở góc trên bên trái trong Minimal và toàn màn hình. Bạn có thể bật các số liệu phụ trên các dòng riêng. **Native** là tốc độ nội dung gốc sau lọc khung lặp, **FG +** là số khung tạo thêm mỗi giây, Số sau mũi tên là tốc độ trình chiếu thực tế. Bảng trực tiếp lấy khoảng 4 giây gần nhất ở nguồn 30–60 fps, mục chẩn đoán giữ tối đa 600 mẫu độ trễ. GPU và CPU là mức sử dụng toàn máy. RAM ước tính từ các trang đang hoạt động, bị khóa trong bộ nhớ và đã nén. Các đồng hồ cập nhật mỗi giây khi hiển thị. Dấu gạch ngang cho biết chưa có số đo.
- Trong **Audio**, chọn đầu vào HDMI tương ứng với card. Khi đang phát, dùng thanh cạnh biểu tượng loa trong Minimal hoặc toàn màn hình để chỉnh 0–100% mà không thay đổi âm lượng hệ thống. Di chuột để hiện lại các nút khi toàn màn hình.
- **Display → Color → Sharpness** làm nét thích ứng theo độ tương phản và giảm lực ở chữ tương phản cao. **Look** có ba kiểu màu Subtle, Vivid và Cinema lấy từ [FGNG](https://github.com/Swordpdf/ps5-fgng), chỉ áp dụng khi xuất SDR. Cả hai mặc định tắt, chạy ngay trong bước hiển thị và không thêm khung chờ.
- Trong **Display → Color**, có thể chỉnh **Brightness**, **Contrast**, **Saturation** và **Hue**. Các giá trị mặc định là trung tính. Thay đổi được áp dụng trực tiếp trong Metal mà không khởi động lại capture card, frame generation hoặc HDMI audio.

## Thanh công cụ nổi

| Điều khiển | Chức năng |
| --- | --- |
| Tay cầm đặc | Về bảng nguồn, giữ phiên đang chạy |
| TV | Chế độ Minimal, nhấn Esc để trở về |
| Thanh trượt | Chế độ Pro với bảng Motion |
| Mũi tên lên | Lưu ảnh chụp số liệu hiện thời dưới dạng CSV, chỉ khi đã có hình |
| Bánh răng | Chọn Graphite, Dusk hoặc Paper, ngôn ngữ, cách ghim thanh và chẩn đoán |
| Tay cầm nét viền | Xem danh sách tay cầm macOS nhận diện |
| Đèn trạng thái | Xám khi nghỉ, cam khi chờ, xanh khi có hình |
| Ba nút cuối | Thu nhỏ, bật hoặc tắt toàn màn hình, đóng cửa sổ |

Thanh mặc định ghim trong Pro. Khi bỏ ghim hoặc chuyển sang Minimal, đưa con trỏ tới mép trên để hiện thanh. Thanh tự thu sau 450 ms khi con trỏ rời đi. Các hiệu ứng tôn trọng cài đặt Reduce Motion.

| Phím | Chức năng |
| --- | --- |
| ⌘↩ | Bắt đầu hoặc dừng |
| ⌘0, ⌘1, ⌘2 | Phát trực tiếp và tắt hiệu ứng hình, 2× High, 2× Fast |
| ⌥⌘D | Ghim hoặc bỏ ghim thanh nổi trong Pro |
| ⌥⌘I | Ẩn hoặc hiện bảng bên phải |
| ⌃⌘F | Bật hoặc tắt toàn màn hình trong Pro và Minimal |
| ⇧⌘M | Mở rộng hoặc thu gọn vùng xem |
| ⌥⌘C | So sánh ảnh gốc với ảnh đã xử lý |
| ⌥⌘S | Bật hoặc tắt bảng số liệu trong Minimal và toàn màn hình |
| ⌥⌘M | Tắt hoặc mở tiếng của capture card |
| ⌥⌘↑, ⌥⌘↓ | Tăng hoặc giảm âm lượng của card 5 điểm phần trăm |

## MLX-DLSS thử nghiệm

**Display → MLX-DLSS · NR** dùng [runtime MLX-DLSS của Laurent](https://github.com/Laurent00TT/dlss5-metal/tree/8297bf8674f5d3f4ccd69849774614bdddacd1e0/runtime) và MLX Swift 0.33.0 trên Apple Silicon. Với HDMI SDR hoặc demo, chọn **Detail** hoặc **Cinema** rồi nhấn **⌥⌘C** để so sánh. Có thể kéo cường độ 0–150%. Rum đưa thay đổi của mô hình lên hình bằng bản đồ biến đổi màu mượt theo vùng, theo phương pháp của [dlss5-metal](https://github.com/Laurent00TT/dlss5-metal/blob/main/docs/article.en.md), để giảm nhấp nháy và nhiễu màu. Look và các chỉnh màu áp sau NR. **Light** chỉ điều chỉnh ánh sáng và màu. Hiệu ứng mặc định tắt mỗi lần mở ứng dụng. Lần đầu khởi động có thể mất vài giây.

Rum phân tích ảnh 640 × 360 và ghép phần thay đổi lên hình gốc ở bước hiển thị. Chuyển động được ước lượng từ video, nên kết quả sẽ khác DLSS 5 tích hợp trong game. [Tài liệu đối chiếu với Veyra](docs/VEYRA-DLSS.md) giải thích chi tiết và có kết quả đo.

**Motion → Engine → Bridgeplay** cho phép chọn Performance, Balanced, Quality hoặc MetalFX 2×. Chọn 2× hoặc 3× trên nguồn SDR để hiện tùy chọn này. Hai công tắc giúp giữ HUD tĩnh và tránh tạo khung khi phát hiện chuyển động không đáng tin cậy. Dùng ⌘1 hoặc ⌘2 để quay lại bộ xử lý Rum. Tích hợp này chỉ xử lý video trong ứng dụng.

**Motion → Engine → LSFG 4** chạy mô hình tạo khung của Lossless Scaling bằng Metal, cho nguồn SDR 16:9 từ 640 × 360 đến 4K. Rum không kèm mã của Lossless Scaling. Bạn cần `Lossless.dll` của mình (bản 3.3.0.0, LSFG 4.0) và Node.js, rồi chạy lệnh dưới đây một lần. Không chia sẻ DLL hoặc gói được tạo ra. Khi thiếu gói, có HDR hoặc khung hình không phải 16:9, Rum dùng bộ xử lý mặc định. Sơ đồ pass lấy từ [FGNG](https://github.com/Swordpdf/ps5-fgng), xem [Tools/LSFG4](Tools/LSFG4/README.md).

```sh
./scripts/make-lsfg4.sh /đường/dẫn/Lossless.dll
```

Bản dựng bằng `scripts/build-release.sh` kèm chương trình phụ RumNR và giấy phép thư viện. Chạy trực tiếp scheme Xcode chỉ có các tính năng xử lý tích hợp. Mô hình dùng thử trên máy phát triển lấy từ [DLSSMac v0.1.6](https://github.com/Mappsnet7/DLSSMac/releases/tag/v0.1.6). Quyền đối với trọng số tách biệt với giấy phép mã nguồn. Chỉ dùng mô hình bạn có quyền sử dụng. Git và gói ZIP không kèm trọng số, ứng dụng cũng không tự tải. Rum tìm `manifest.json` và `weights.safetensors` tại thư mục sau.

```text
~/Library/Containers/app.rum.macos/Data/Library/Application Support/Rum/NeuralRendering.dlssmodel/
```

## Phát triển

Mở `Rum - MACOS.xcodeproj`, chọn scheme **Rum**. Đã kiểm tra trên Xcode 27.3. Để tạo bản cục bộ và ZIP có SHA-256, chạy từ thư mục dự án.

```sh
./scripts/build-release.sh
```

Để chạy kiểm thử, kiểm tra định dạng mã và phát nguồn giả lập trong cửa sổ QA riêng, chạy lệnh sau. Giữ cửa sổ QA ở phía trước trong khoảng 45 giây. macOS có thể giảm số lần trình chiếu khi ứng dụng bị che.

```sh
./scripts/test-studio.sh
```

Kết quả hiện trong Terminal và phần thử giao diện được ghi tại `.build/qa/smoke.log`. Chỉ số p50 và p95 tính từ lúc Rum nhận khung hình đến lúc trình chiếu. Độ trễ từ tay cầm, bộ đệm trong card và phản hồi của tấm nền nằm ngoài phép đo. CSV chỉ gồm số liệu của thời điểm xuất, không lưu video hoặc âm thanh.

## Nguồn gốc

Rum phát triển từ [PlayGlide](https://github.com/eliosxie/PlayGlide/tree/949b8d0ca77a34d4aff30e3de0fc82f709c37955) của eliosxie theo [GPL-3.0](LICENSE). Giao diện Pro và hành vi của thanh công cụ tham khảo [Veyra](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/qml/Veyra/TopDock.qml). Các tài liệu PlayGlide trong docs lưu lại lịch sử upstream. Xem thêm [14 kho tham khảo về giao diện và chuyển động](docs/MOTION-REFERENCES.md).

Biểu tượng ứng dụng là chữ R. Logo đội ngũ ở dòng “Developed by PSVIETHOA Team” lấy từ [hồ sơ PSVIETHOA](https://github.com/psviethoa).

Rum dùng định danh riêng `app.rum.macos`, App Sandbox và Hardened Runtime. Chỉ cho phép đọc ghi tệp người dùng trực tiếp chọn qua hộp thoại hệ thống. Bộ kiểm tra cập nhật chỉ gọi GitHub Releases của dự án, chạy tối đa một lần mỗi 24 giờ và không tự tải hay thay thế ứng dụng.

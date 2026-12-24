# Veyra xử lý DLSS từ HDMI như thế nào?

Đối chiếu ngày 18/12/2026 với [Veyra 2.2.4](https://github.com/Likely7/Veyra-NRVideo/tree/a9d5e0bac7531af2fb0958c6f930e61a5824d831). Đây là kết quả đọc mã nguồn Windows và đo thử Rum trên Mac M5 Pro. Chưa chạy Veyra trên một máy RTX cùng nguồn HDMI để đối chiếu chất lượng hình.

## Tại sao có thể làm được trên video

Capture card gửi các điểm ảnh đã hiển thị. Nó thiếu dữ liệu cảnh 3D, bản đồ độ sâu và vector chuyển động do game dựng. Veyra tự tạo một phần thông tin còn thiếu từ video. Chẳng hạn, một ô tường có hoa văn có thể được nhận ra ở hai vị trí liên tiếp để ước lượng độ dịch chuyển. Vùng vừa hiện ra sau lưng nhân vật thì không có điểm tương ứng ở khung trước.

| Bước | Bằng chứng từ Veyra | Cách Rum xử lý |
|---|---|---|
| Ước lượng chuyển động | [Chọn NVOF, FidelityFX hoặc GPU DIS](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/pipeline/EnhanceGraph.cpp#L1746-L1790) | Detail và Cinema dùng NativeOpticalFlow trên các khung thật, ưu tiên VideoToolbox, có đường Vision dự phòng. |
| SR, tăng độ phân giải | [DLSS SR nhận ảnh, chuyển động ước lượng hoặc 0 và độ sâu 0](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/pipeline/EnhanceGraph.cpp#L5684-L5697) | MetalFX Spatial tăng kích thước ảnh khi chọn đích lớn hơn đầu vào. |
| NR, tái tạo hình ảnh | [Tham số NR với depth bằng 0](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/pipeline/EnhanceGraph.cpp#L5933-L5956) và [lời gọi NGX](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/pipeline/EnhanceGraph.cpp#L5998-L6006) | RumNR chạy mô hình cục bộ với MLX Swift, ở 640 × 360. Độ phân giải hiển thị vẫn theo lựa chọn của người dùng. |
| Ghép thay đổi nhỏ lên ảnh gốc | [NrResidualComposite](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/shaders/NrResidualComposite.hlsl#L135-L184) lấy hiệu giữa kết quả AI và đầu vào AI, ưu tiên điểm gần màu ảnh gốc | Từ tháng 12/2026, Rum khớp một phép biến đổi màu cục bộ (guided filter, lưới 160 × 90) từ đầu vào và đầu ra của mô hình, làm mượt theo thời gian rồi áp lên điểm ảnh của khung đang hiển thị. Vẫn bảo vệ trắng và đen. Có thể chỉnh 0–150%. |
| Ổn định khi chuyển động | [NrTemporal](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/shaders/NrTemporal.hlsl#L1-L19) và [NrReuseWarp](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/shaders/NrReuseWarp.hlsl#L1-L17) có nhiều cách ổn định, gồm dịch phần chênh lệch theo chuyển động | Rum dùng lịch sử trong mô hình. Lúc hiển thị, khung nội suy có thể phối hai kết quả liền kề theo thời gian. Khi thiếu kết quả mới, chi tiết giảm dần về mức ánh sáng đã lọc. Rum chưa triển khai đầy đủ cơ chế dịch phần chênh lệch của Veyra. |
| FG, tạo thêm khung | [Thứ tự đồ thị hiệu ứng](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/pipeline/EnhanceGraph.cpp#L951) có thể đưa NR trước FG | FG của Rum chạy song song với việc ước lượng NR. Rum ghép hiệu ứng ở bước hiển thị nên không bắt luồng HDMI đợi AI. |

[Veyra phân biệt các bản NR](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/README.md#L166-L170), gồm NVIDIA original cho RTX 50, SF310.9.16 cho RTX 20–50 và AMD NR thử nghiệm cho RX 7000/9000. Nhánh NVIDIA sử dụng [NGX D3D12](https://github.com/Likely7/Veyra-NRVideo/blob/a9d5e0bac7531af2fb0958c6f930e61a5824d831/src/ngx/DlssNrRuntimeAdapter.cpp#L20-L26). Apple Silicon không cung cấp nhánh này. [Tích hợp DLSS 5 của NVIDIA](https://www.nvidia.com/en-us/geforce/news/dlss5-breakthrough-in-visual-fidelity-for-games/) có thể nhận chuyển động từ chính game. Vì thế cần tách biệt kết quả tái tạo từ HDMI và kết quả bên trong game.

## Lựa chọn cho Rum

- **Chơi phản xạ nhanh** dùng ⌘0 và tắt NR. Chế độ này tránh chờ khung kế tiếp để nội suy.
- **Game 30 fps trên HDMI 60 Hz** thử Motion → 2× → Bridgeplay → Balanced, bật Protect static HUD. Nếu thường xuyên mất khung giữa khi lia máy, thử tắt Skip unsafe motion hoặc chuyển sang Rum Fast bằng ⌘2. MetalFX chỉ dùng cho 2×, cần làm nóng lịch sử. HDR quay về bộ xử lý Rum.
- **Đối chiếu hình ảnh** bật Display → MLX-DLSS · NR → Detail 100%, sau đó ⌥⌘C. Cinema đổi cấu hình của mô hình. Light chỉ chỉnh ánh sáng. Nên thử cùng một cảnh tĩnh rồi lia máy để kiểm tra viền chữ và vùng bị che. Khung bên trái là hình tham chiếu, bên phải là kết quả tổng hợp. Tắt FG và upscale để chỉ so riêng NR.
- **Giới hạn** gồm mô hình cục bộ tách khỏi gói phát hành, NR chỉ cho nguồn SDR từ thẻ thu hoặc demo, hiệu ứng có thể yếu đi khi chuyển động nhanh. Không có cam kết chất lượng ngang RTX.

[Bridgeplay](https://github.com/raymondchins/Bridgeplay) chuyển yêu cầu DLSS của trò chơi Windows qua MetalFX trong D3DMetal. Rum dùng [phần tính toán nội suy độc lập](https://github.com/raymondchins/Bridgeplay/blob/7839e2c13b4280bc0aee0cb52864fdf7ae82862f/overlay-shim/framegen.m), hỗ trợ 2×/3× trên SDR, ba mức chất lượng và MetalFX 2× nếu thiết bị hỗ trợ. Steam, Wine, GPTK, sửa chữ ký, chuyển tiếp tay cầm sang game Windows và thiết lập từng game nằm ngoài bộ xử lý HDMI. Rum không sửa hay cài Steam.

## Kết quả trên M5 Pro

Trong phép thử riêng dùng [bộ xử lý gtrg55](https://github.com/gtrg55/dlss5-macos-overlay) với [runtime Laurent](https://github.com/Laurent00TT/dlss5-metal/tree/8297bf8674f5d3f4ccd69849774614bdddacd1e0/runtime), mẫu chuyển động nhân tạo 1920 × 1080 ở cấu hình Natural mất trung bình 16,67 ms khi phân tích ở 512 × 288, 23,20 ms ở 768 × 432 và 79,60 ms ở 1920 × 1080. Mỗi mức đo 32 lần sau 8 lần làm nóng. Đây là thời gian tính thử, không phải độ trễ chơi game.

Bảng sau dùng chính Rum QA với tín hiệu demo 30 khung khác nhau mỗi giây trên đường truyền 60 Hz, mỗi mẫu 4 giây, cửa sổ ở phía trước. Chỉ tính thời gian từ khi Rum nhận khung gốc tới lúc Metal hiển thị. Con số không gồm độ trễ từ tay cầm tới máy chơi game, HDMI, phần cứng thu hoặc thời gian đáp ứng điểm ảnh.

| Chế độ | FPS hiển thị | Độ trễ trung vị | Phân vị 95% |
|---|---:|---:|---:|
| Rum High 2× và Detail, lượt cuối | 60,17 | 52,51 ms | 61,49 ms |
| Bridgeplay Balanced 2× và Detail, lượt cuối | 58,93 | 39,58 ms | 56,13 ms |
| Bridgeplay MetalFX 2× và Cinema, lượt thứ hai | 58,99 | 42,50 ms | 50,53 ms |

Các số trên chỉ là mẫu ngắn. Khoảng cách giữa hai khung có thể vượt 33 ms ở một số thời điểm. FPS trung bình gần 60 chưa chứng minh mọi khung đều được hiển thị đều nhau.

## Kiểm tra với Elgato 4K X

Bản phát hành cục bộ nhận 1920 × 1080, 60 Hz, 420v, SDR, khoảng 30 khung gốc khác nhau mỗi giây. Các số sau là những lần đọc bảng trạng thái khi game đang chạy, không phải chạy lại cùng một cảnh. Thời gian NR thuộc tiến trình chạy song song, không cộng thêm trực tiếp vào độ trễ đã đo.

| Cấu hình | FPS hiển thị quan sát được | Ghi chú |
|---|---:|---|
| Rum Fast 2×, NR tắt | 59,3 | Độ trễ p50 51,8 ms |
| Bridgeplay Balanced, bật Skip unsafe motion | 30,9–59,8 | Có lúc chỉ thêm 0,8–7,9 FPS. Bộ lọc toàn khung có thể loại rất nhiều khung trong cảnh khó. |
| Bridgeplay Balanced, tắt Skip unsafe motion, giữ Protect static HUD, Cinema 100% | 59,7–60,2 | Mẫu 29,9 gốc + 29,9 tạo thêm cho 59,8 FPS. Độ trễ p50 43,2–43,4 ms. NR khoảng 19–22 ms sau khi khởi động. |

Khi cần ưu tiên độ đều ở 2×, có thể tắt **Skip unsafe motion**. Nếu có bóng đôi hoặc biến dạng ở cảnh lia máy, bật lại công tắc hoặc dùng **⌘2**. Độ trễ và FPS thay đổi theo cảnh. Thời gian chênh âm thanh báo trên bảng ở lần đọc cuối khoảng −42 ms, chưa hiệu chuẩn đồng bộ nghe nhìn bằng tín hiệu flash và click.

Thử riêng bộ xử lý RumNR bằng cùng một ảnh tĩnh nhân tạo 640 × 360 gửi liên tiếp 22 lần cho mỗi cấu hình. Bỏ 10 lần đầu và tính sai khác tuyệt đối trung bình trên ba kênh RGB, thang 0–255, trước khi ghép lên khung gốc. Detail thay đổi trung bình 5,04 mức so với đầu vào và 0,50 mức giữa hai lần liên tiếp. Cinema thay đổi 9,47 mức so với đầu vào và 0,69 mức giữa hai lần liên tiếp. Cinema có hiệu ứng mạnh hơn trên mẫu này. Phép đo này không đánh giá chất lượng nghệ thuật hay đảm bảo mọi cảnh game đều hết nhấp nháy.

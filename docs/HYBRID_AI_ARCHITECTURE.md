# Trợ lý AI — kiến trúc Hybrid AI

## Mục tiêu

Giữ APK nhẹ, có AI online và AI chạy thật trên thiết bị khi không có mạng. Không đóng gói trọng số mô hình vào APK. Mọi tính năng offline phải có trạng thái rõ ràng: chưa tải mô hình / đã tải / đang nạp / sẵn sàng / lỗi.

## Quyết định kỹ thuật

### 1. Engine offline

- Runtime: llama.cpp qua JNI/C++.
- ABI ưu tiên: arm64-v8a. Thiết bị không tương thích native engine vẫn dùng được chế độ online.
- Android minSdk giữ 26; CMake cross-compile đặt Android platform tương thích minSdk.
- CPU backend portable trước; chỉ bật tối ưu SIMD/CPU sau khi kiểm tra thiết bị, tránh binary chỉ chạy trên một SoC.
- Không dùng OpenMP ở bản Android đầu tiên; không bật GGML_NATIVE khi cross-compile.
- Context mặc định 2048 token ở cấu hình tiết kiệm RAM; cho phép nâng lên 4096 sau benchmark.
- Nạp model trên worker thread, có thể hủy; giải phóng context/model khi đổi model hoặc Activity đóng.

### 2. Model mặc định

- Model chính đề xuất: Qwen2.5-3B-Instruct GGUF.
- Quant mặc định: Q4_K_M (khoảng 1.9–2.1 GB tùy bản phân phối), ưu tiên chất lượng tiếng Việt hơn bản 1.5B. Trên thiết bị 12 GB RAM, đây là cấu hình mục tiêu ban đầu; phải đo RAM thực tế và tự giảm context nếu thiếu bộ nhớ.
- Preset tiết kiệm: Q3_K_M (khoảng 1.6–1.7 GB). Preset chất lượng cao: Q5_K_M (khoảng 2.2–2.4 GB) chỉ khi benchmark xác nhận còn đủ RAM.
- Model nhỏ Qwen2.5-1.5B Q4_K_M (~1 GB) là phương án dự phòng cho máy yếu/dung lượng thấp.
- Nguồn tải cần cố định repository, filename và revision; xác minh SHA-256 trước khi đánh dấu cài đặt hoàn tất.
- Tải vào thư mục riêng của ứng dụng hoặc SAF; không yêu cầu quyền truy cập toàn bộ bộ nhớ.
- Model không được nhúng vào APK/AAB.

### 3. Router online/offline

1. Chế độ Tự động: thử online nếu endpoint đã cấu hình và có mạng.
2. Nếu online lỗi mạng/timeout, chuyển offline nếu model đã được xác minh và native engine sẵn sàng.
3. Lỗi HTTP xác thực/giới hạn API (401/403/429) không tự động lặp vô hạn; thông báo rõ và cho phép người dùng chọn offline.
4. Chế độ Online và Offline thủ công luôn có thể ép chọn.
5. Không gửi nội dung hội thoại lên mạng khi đang ở chế độ Offline.
6. Hiển thị nguồn xử lý của từng câu trả lời: Online hoặc Trên thiết bị.

### 4. Giao diện / trạng thái

- Cài đặt có mục AI trên thiết bị: tên model, dung lượng dự kiến, tiến độ tải, xác minh, xóa model, trạng thái engine.
- Nút tải model chỉ bắt đầu khi người dùng xác nhận dung lượng.
- Chat dùng cùng định dạng history hiện tại; giới hạn lịch sử theo ngân sách token, không gửi toàn bộ localStorage.
- Sinh token trên background thread; UI nhận callback theo từng đoạn để hiển thị streaming.
- Có nút dừng sinh; không để tác vụ native treo Activity.

## Lộ trình triển khai an toàn

1. Giữ nhánh main làm bản ổn định; phát triển trên `feature/native-offline-ai`.
2. Thêm NDK/CMake và build thư viện llama.cpp cho arm64-v8a trên CI; trước tiên chỉ kiểm tra liên kết JNI và không ảnh hưởng đường online.
3. Viết JNI tối thiểu: nạp model, tạo context, sinh phản hồi, hủy tác vụ, giải phóng tài nguyên.
4. Thêm bộ quản lý model tải tiếp tục được, kiểm tra HTTP Range, SHA-256 và dung lượng trống.
5. Thêm UI trạng thái model và router tự động online/offline.
6. Build APK trên CI, kiểm thử cài đặt/khởi động và chức năng online; sau đó cần kiểm tra thực tế trên điện thoại để đo RAM, tốc độ token/s, nhiệt độ và pin.
7. Chỉ merge vào main khi build thành công và luồng online cũ vẫn hoạt động.

## Tiêu chí nghiệm thu offline

- Sau khi tải model, bật chế độ máy bay vẫn nhận được câu trả lời thực sự từ model local.
- Không có request mạng khi ở chế độ Offline.
- Tải dở có thể tiếp tục hoặc xóa sạch; file lỗi hash không được nạp.
- Dừng sinh và đóng ứng dụng không làm crash native engine.
- Thiết bị thiếu RAM nhận thông báo dễ hiểu thay vì treo/crash.
- Ghi nhận benchmark thực tế; không cam kết tốc độ trước khi chạy trên máy thật.

## Giới hạn đã biết

Bản APK hiện tại vẫn là WebView + API client. Local endpoint hiện tại là máy chủ tương thích do người dùng chạy riêng; chưa phải suy luận offline nhúng trong APK. Tài liệu này là đặc tả triển khai, không phải tuyên bố rằng llama.cpp hoặc model đã được tích hợp.

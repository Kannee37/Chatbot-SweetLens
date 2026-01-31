# Chatbot cho SweetLens
## Tổng quan
Chatbot này là một phần nhỏ trong dự án Photobooth_AI. Chatbot này được finetune để học phong cách trả lời và trả lời thông qua dữ liệu được cung cấp với RAG.

## Mục tiêu
Chatbot được tích hợp nhằm hỗ trợ tương tác giữa người dùng và hệ thống thông qua ngôn ngữ tự nhiên. Chatbot không trực tiếp tham gia vào quá trình biến đổi ảnh mà đóng vai trò điều hướng, hướng dẫn và cung cấp thông tin cho người dùng trong suốt quá trình sử dụng dịch vụ Photobooth.

## Dữ liệu
### Dữ liệu huấn luyện
Dữ liệu sử dụng cho chatbot được xây dựng nhằm phục vụ cho việc điều chỉnh hành vi phản hồi của mô hình. Bộ dữ liệu được xây dựng thủ công gồm 183 cặp câu hỏi - đáp, số ít liên quan đến hệ thống Photobooth AI như mô tả chức năng, thông tin dịch vụ và hướng dẫn sử dụng.

### Dữ liệu tri thức (RAG)
Tập dữ liệu này bao gồm các thông tin liên quan đến hệ thống Photobooth AI như mô tả chức năng, nội dung dịch vụ, nội quy, chính sách và hướng dẫn sử dụng.
Dữ liệu RAG được cung cấp bởi quản trị viên – chủ sở hữu hệ thống Photobooth AI, sau đó được tiền xử lý và chia nhỏ thành các đoạn văn bản phù hợp cho việc truy xuất.

## Mô hình
* Mô hình base: Qwen/Qwen2.5-3B-Instruct
* Mô hình embedding: VoVanPhuc/sup-SimCSE-VietNamese-phobert-base

## Kết quả
Chatbot có thể trả lời đúng theo phong cách mong muốn. Câu trả lời không bị quá lan man hoặc bịa.

## Ghi chú
1. Cần cài: pip install -r requirements.txt
2. (terminal 1) Mở 1 cửa sổ PowerShell mới. đi tới llama.cpp/build/bin/Release (cd)
	chạy:
	.\llama-server.exe --model sweetlens_Q4_K_M.gguf --port 8000 --threads 6 --ctx-size 4096

3. (terminal 2) python chatbot.py
4. (terminal 3) .\cloudflared.exe tunnel --url http://localhost:5000

# Phản tư Day 22

Bản nháp có AI hỗ trợ; người học cần đọc, xác nhận và bổ sung nhận xét cá nhân trước khi nộp.

1. Với p=0.95 và G=8, p^8+(1-p)^8=0.6634204313281248. Nhóm đồng reward có advantage bằng 0, gradient policy bằng 0 khi beta=0 và scale theo nhóm. Log step 1 có zero-std GRPO=0.25, DAPO=0; step 60 cả hai bằng 1 (`results/own/*_log.jsonl`). Các batch và policy này khác giả định p=0.95 cố định nên không cần bằng xác suất lý thuyết.

2. Dev base format=0.99375 nhưng pass@1=0.5546875, còn DAPO format=1 và pass@1=0.9984375 (`results/dev.json`): tăng format đơn thuần không giải thích được mức tăng correctness. Tính trên mọi completion (gồm greedy), mẫu đạt C1 là mẫu parse được, correctness có xét truncation: dev base 442/795=0.555975, GRPO 789/799=0.987484, DAPO 799/800=0.99875; held-out base 538/996=0.540161, GRPO 958/990=0.967677, DAPO 981/999=0.981982. Nguồn `results/own/dev.jsonl`, `results/own/heldout.jsonl`, chấm qua `parse_final_line` và `verify_final_line`. Mức tăng chủ yếu gắn với tính đúng, không chỉ format; chưa tách được nguyên nhân nhân quả từng thành phần train.

3. pass@4 là hàm phi tuyến của tỷ lệ đúng mỗi bài nên xếp hạng trung bình có thể khác pass@1. Dev GRPO và DAPO đều pass@4=1 dù pass@1 lần lượt 0.9828125 và 0.9984375 (`results/dev.json`). Entropy cao có thể tăng khám phá nhưng không bảo đảm đúng hơn. DAPO entropy step 60 thấp hơn GRPO, chỉ là quan sát trong batch train.

4. CI dev DAPO−GRPO pass@1=[0.0046875,0.0265625], không chứa 0 (`results/dev.json`); CI held-out=[0.01375,0.04625], cũng không chứa 0 (`results/metrics.json`). Với 200 bài Bernoulli độc lập p=0.5, SE một tỷ lệ≈sqrt(0.25/200)=0.0354. Muốn biên 95% 0.03 cho một tỷ lệ cần khoảng 1.96²×0.25/0.03²≈1068 bài. Đây không phải power cho delta ghép cặp: SE delta=s_delta/sqrt(N), phụ thuộc tương quan và family. Power 80% cho delta=0.03 có thể xấp xỉ N=(1.96+0.84)²×s_delta²/0.03² từ pilot độc lập; cần xét seed train và phân tầng.

5. Chỉ so hai cấu hình tổng thể, chưa quy cải thiện cho một thành phần. Đối chứng trên dev: cùng dữ liệu, seed, số bước, prompt, decode và reward, chỉ thay epsilon_high từ 0.2 sang 0.28; sau đó thử từng thành phần và lặp nhiều seed. Không chọn ablation theo held-out.

6. Báo động khi weak reward tăng nhưng strict accuracy không tăng, FPR hoặc inflation tăng. Reward tăng có thể do exploit hoặc nhớ train; cần chấm lại completion bằng strict trên dev rồi xác nhận held-out sau khi khóa protocol. Bank kiểm thử có weak FPR 0.625 và strict FPR 0, chưa phải FPR của model thật.

7. RLVR phù hợp khi có verifier tự động đáng tin như tồn kho nguyên hoặc code có test. SFT phù hợp khi có lời giải mẫu tốt để học cách giải và format. DPO phù hợp khi có cặp ưu tiên chất lượng nhưng khó viết verifier, ví dụ diễn đạt. Chọn theo tín hiệu thực sự thu được và kiểm thử chất lượng tín hiệu trước train.

Khai báo AI: Codex hỗ trợ đọc hướng dẫn, triển khai tám module CPU, viết regression, chạy kiểm tra, đánh giá dev/held-out và soạn báo cáo/phản tư. Kiểm lại bằng test công khai, frozen hash, check-run, trace và protocol đã khóa trên run người học cung cấp. Không tạo log hoặc completion giả. Người học chịu trách nhiệm hiểu code và xác nhận bản phản tư.

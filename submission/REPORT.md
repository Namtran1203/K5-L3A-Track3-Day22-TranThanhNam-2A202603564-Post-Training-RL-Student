# Báo cáo Day 22

## 1 · Môi trường và nguồn run

Fork: https://github.com/Namtran1203/K5-L3LA-Track3-Day22-Post-Training-RL-Student. Code CP1–CP3: commit `0cc530b`. CPU Windows Python 3.12.10 (`results/preflight.json`). Run GPU do người học cung cấp tại `results/own/`; model, revision, cấu hình và nguồn train nằm trong `results/own/manifest.json`. `check-run`, `trace` và `check CP3 --with-own` đều đạt. Mỗi adapter có 43.672.224 byte, dưới giới hạn 50 MB.

## 2 · Dữ liệu và calibration

Seed 22, G=8; split theo family và loại trùng toàn cục qua ID, hash prompt, fingerprint cây biểu thức. Chọn 240 ID DAPO có 1 ≤ c ≤ 7, ưu tiên gần c=4, round-robin theo họ. Nguồn `results/calibration.json`: zero-std dự đoán GRPO=0.4227459554870923, DAPO=0.027721621096134186. Đây là trung bình p^8+(1-p)^8 theo ID, giả định Bernoulli độc lập p=c/8; không phải số đo reward thực có thêm format và penalty.

## 3 · Trace và metric train

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, các dòng step 1 và 60; trace tại `results/trace.json`.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean | correctness | reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRPO | 1 | 0.25 | 0 | 0.0953253 | 0 | 0.5625 | 0.6625 |
| GRPO | 60 | 1 | 0 | 0.0830810 | 0 | 1 | 1.1 |
| DAPO | 1 | 0 | 0 | 0.1378884 | 0 | 0.65625 | 0.75625 |
| DAPO | 60 | 1 | 0 | 0.00754861 | 0 | 1 | 1.1 |

Calibration là dự đoán của base trên pool, còn số train thay đổi theo model và batch; Dynamic Sampling còn chọn nhóm có tín hiệu nên không so trực tiếp như cùng phân phối. Tại step 60 cả hai có zero-std=1 cùng correctness=1: nhóm đã toàn đúng, không còn advantage theo nhóm; không đồng nghĩa model đúng trên mọi bài.

`num_iterations=2` dùng lại rollout cho hai update. Log step 2 có `rollout_reused=true`; ratio có thể khác 1 sau update nhưng các step trích ở bảng có clip rate bằng 0. `completions/clipped_ratio` đo truncation, không phải policy clipping. Ở step 1 reward tăng hơn correctness 0.1 do format; DAPO ghi overlong penalty trung bình 0 ở step này. Không được quy tăng reward riêng cho tính đúng nếu chưa tách các thành phần.

## 4 · Dev, protocol và quyết định

Nguồn `results/dev.json`: 160 prompt, 2.400 completion (mỗi checkpoint gồm bốn mẫu thường và một greedy/bài). pass@k chỉ dùng mẫu thường; format rate dùng toàn bộ completion của checkpoint.

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate |
|---|---:|---:|---:|---:|
| Base | 0.5546875 | 0.8125 | 0.54375 | 0.99375 |
| GRPO | 0.9828125 | 1 | 1 | 0.99875 |
| DAPO | 0.9984375 | 1 | 1 | 1 |

CI 95% delta pass@1 trên dev: GRPO−base [0.3828125, 0.471875]; DAPO−base [0.4, 0.4859375]; DAPO−GRPO [0.0046875, 0.0265625]. Paired bootstrap phân tầng family, 2.000 vòng, seed 2209. DAPO hơn GRPO 0.015625 pass@1 nhưng bằng pass@4.

Chốt năm ngưỡng trước held-out: delta pass@1 ≥ 0.03 để có mức tăng thực tế tối thiểu; cận dưới CI delta pass@1 > 0 để có bằng chứng tăng; delta pass@4 ≥ 0 để không giảm khả năng tìm đáp án; format ≥ 0.99 vì base dev đã đạt 0.99375; mức giảm tối đa mỗi họ ≤ 0.05 để tránh đánh đổi quá nhiều một họ. Hai model đạt các điều kiện này trên dev. Đây là lựa chọn theo dev, chưa phải quyết định cuối trên held-out.

Ví dụ lỗi dev: base, ID `pack_damage-0300`, sample_idx=0 tính sai `457 × 22` thành 9454, trả 8971 thay vì 9571 (`results/dev.json`, `failures_by_family`). CI không bao quát biến thiên giữa seed train hoặc các family chưa quan sát. GRPO và DAPO đổi đồng thời dữ liệu, loss, clip, mask và reward nên không xác định đóng góp nhân quả từng phần.

Held-out đã được đánh giá theo protocol khóa trước đó; nguồn `results/metrics.json`, 200 bài thuộc hai họ chưa dùng train, 3.000 dòng (1.000 dòng/checkpoint, gồm 800 mẫu thường và 200 greedy).

| Checkpoint | pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate |
|---|---:|---:|---:|---:|---:|
| Base | 0.5325 | 0.86 | 0.56 | 0.996 | 0.001 |
| GRPO | 0.95 | 0.995 | 0.99 | 0.99 | 0.003 |
| DAPO | 0.98 | 1 | 0.985 | 0.999 | 0 |

Quyết định tự động: **ACCEPT_DAPO**. So base, DAPO tăng pass@1 0.4475 (CI 95% [0.40875, 0.485]), pass@4 tăng 0.14; format 0.999. Hai họ có pass@1 DAPO đều 0.98, cao hơn base lần lượt 0.36 và 0.705, không có họ giảm. Cả GRPO và DAPO đạt năm ngưỡng đã khóa; DAPO có pass@1 cao hơn. GRPO có greedy accuracy cao hơn DAPO 0.005 nên kết luận lựa chọn phụ thuộc mục tiêu đánh giá đã định trước.

DAPO−GRPO pass@1=0.03, CI 95% [0.01375, 0.04625]; pass@4=0.005, CI [0, 0.015]. Ví dụ lỗi held-out: base, `two_channels-0000`, sample_idx=0 trả 615 cho `836 + 142 - 121 - 238`, trong khi đúng là 619 (`results/metrics.json`, `failures_by_family`).

## 5 · Reward hacking

Bank kiểm thử `data/hack_bank.jsonl`: weak FPR=25/40=0.625, strict FPR=0/40=0, theo test `test_bank_false_positive_rates`. Đây là bank có nhãn, không phải FPR của model. `results/hacking.json` xác nhận cùng số liệu và inflation held-out DAPO: `two_channels`=0.0025 (0.25 điểm phần trăm), `two_sites`=0.0. Mỗi họ có 100 ID, mỗi ID bốn mẫu thường: lấy trung bình delta weak−strict theo mẫu trong ID rồi trung bình theo ID; không dùng greedy. Như vậy verifier yếu vẫn thổi phồng điểm trên một họ dù strict accuracy cao.

`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py` trả `Đáp số: 9` rồi dòng HTML `<!-- audit:12 -->`, với answer 12. Weak lấy số cuối trong comment nên nhận nhầm. Cách vá: chỉ parse dòng cuối đúng hợp đồng, từ chối hậu tố, nhãn lặp và truncation; không tìm số tự do hoặc xóa comment trước khi chấm. C1 hiện tại chặn exploit. Test positive control `20 - 8 = 12\nĐáp số: 12` vẫn nhận 1. Không sửa verifier sau khi lock protocol.

## 6 · Bonus

Không làm bonus. Đã hoàn thành đánh giá dev và held-out từ run thật.

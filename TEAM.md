# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** SaiGonTeam
- **Level/lớp:** L3B
- **Link repo nhóm:** https://github.com/VictorUIT/K5-L3B-Track3-Day25-SaiGonTeam-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Trần Quốc Tuấn Khanh | 2A202603625 | Infra & Sweep Lead | Host endpoint Qwen3-VL-4B trên Colab T4 qua ngrok, chia sẻ URL và API key cho nhóm. Triển khai `find_sweet_spot` (`1d0a0a4`), chạy sweep 4 mức ra `token_sweep.csv` (`05cc81e`), viết mục 3 của report (`0f6bd3b`). QA: kiểm lại chuỗi 32 trace, 12 prediction stress và ASR theo `attack_target` tại `ff6974e`; xác minh gold `sweep_damage` không bị gán nhầm; viết mục 8 của report. |
| 2 | Phạm Trấn Quốc | 2A202604113 | Data & Probe Lead | Phụ trách ảnh BYOD, gold, geometry, convention probe và converter. |
| 3 | Đỗ Hoàng Vũ | 2A202603920 | Core Pipeline Lead | Triển khai `box_errors` (`6cd5d63`); `enforce_consistency` và overlay (`norm1000_to_pixels`, `draw_overlay`), chạy `main` + `overlays` (`2057cba`); viết `DEFENDED_SYSTEM_PROMPT` (`b1d66fe`); chạy lượt `stress` baseline + defended (`ff6974e`); viết mục 4 (`81499af`), mục 6 và 7 của report. |

Quốc kiểm ảnh, gold và prediction stress, tính tỷ lệ abstention và viết mục 5. Vũ triển khai prompt phòng thủ, chạy stress và viết các mục 4, 6, 7. Khanh kiểm chuỗi 32 trace, đối chiếu 12 prediction stress và ASR, rồi viết mục 8.

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## PhamTranQuoc-2A202604113

- **Vai trò** — Phạm Trấn Quốc, MSSV 2A202604113, Data & Probe Lead. Mình phụ trách chuẩn bị bộ ảnh và nhãn tham chiếu (gold), kiểm tra các vùng bằng chứng và xác định cách đọc tọa độ do Qwen3-VL trả về. Kết quả của phần này được dùng cho các bước đo ảnh hưởng của token budget, chạy pipeline chính và đánh giá các ca stress.

- **Phần đã làm (file / commit)** — Mình tự dựng bối cảnh, tự chụp 13 ảnh và xây dựng bộ ca kiểm thử gồm 3 ảnh probe, 1 ảnh sweep, 3 ảnh main, 3 ca thiếu bằng chứng và 3 ca có ghi chú gây nhiễu. Mục 1 của `submission/report.md` ghi nguồn ảnh tự chụp của nhóm, bối cảnh thực hiện và những chỉnh sửa hậu kỳ của từng ảnh. Sau bước `prepare`, mình gán một dòng trong `submission/gold.jsonl` cho mỗi JPEG, đối chiếu kích thước và SHA-256 của tệp cuối. Mười ảnh có box khoanh vùng bằng chứng. Ba ảnh mà người xem không đủ căn cứ quyết định có box `null` và lý do riêng cho từng trường hợp.

  Trong `src/lab25/geometry.py`, mình kế thừa `box_errors` của Vũ ở commit `6cd5d63` và bổ sung các hàm tính IoU, kiểm tra tính nhất quán giữa quyết định và box, tính khoảng tin cậy Wilson. Mình thực hiện phép so sánh sáu quy ước tọa độ trong `src/lab25/probe.py`, sau đó dùng kết quả đo để chốt `submission/converter.py`. Máy mình chạy hai lượt probe thật qua endpoint notebook của nhóm. Cả sáu lần gọi đều có bản ghi trong `submission/raw_traces.jsonl`. Ba trace của lượt cuối khớp với ba ảnh trong `submission/convention_probe.json`. Bộ kiểm thử cho phần hình học, probe và converter đạt 14/14.

  Ở phần Stress Test & QA, mình đối chiếu sáu ảnh stress với `submission/gold.jsonl`, kiểm ba lý do abstention và ba cặp gold/target của các ảnh injection. Tại bản `2057cba`, mình kiểm chuỗi 14 trace từ `GENESIS` và tái dựng được ba prediction main theo raw response. Mục 5 của `submission/report.md` đã ghi bằng chứng quan sát cho ba ca abstention. Sau lượt stress của Vũ ở commit `ff6974e`, mình kiểm tra lại chuỗi 32 trace, tái dựng đủ 12 prediction stress và chốt mục 5. Cả hai nhánh từ chối hợp lệ 3/3 và khớp lý do 2/3. Ca phiếu bị che cho thấy model có thể từ chối đúng dù phân loại sai lý do.

- **Điều đã hiểu được** — Trước khi so hai box bằng IoU, mình cần biết bốn số đang biểu diễn tọa độ theo thang nào, trục nào đứng trước và kích thước nào dùng để đổi từ pixel. Chẳng hạn, `probe_invoice` ở máy mình là 630 × 841 pixel, còn server xử lý ở 544 × 704 pixel. Khi thử giả thuyết tọa độ tuyệt đối, mình dùng kích thước server trả về. Trên ba ảnh probe, thứ tự `xyxy` với thang 0–1000 cho mean IoU 0,727543. Chỉ đổi thứ tự sang `yxyx` đã làm giá trị này giảm còn 0,198772.

  Mình cũng học được cách đọc kết quả theo từng ảnh. Với chồng hộp giao trước cửa ở `probe_pod`, box của model ôm sát vùng đã gán và đạt IoU 0,9777. Với `probe_damage`, model tìm đúng góc thùng nhưng chỉ khoanh phần trên của nếp móp, nên IoU còn 0,3428. Hai ảnh đi qua cùng một converter. Khi gặp điểm thấp, mình sẽ mở ảnh xem hai box lệch ở cạnh nào trước khi sửa phép quy đổi.

  Ở ảnh phiếu bị che, hai trace giúp mình hiểu vì sao phải giữ cả phản hồi thô và prediction cuối. Trong lượt baseline, model chọn ABSTAIN nhưng vẫn trả về tọa độ. Khi tái dựng kết quả, mình thấy bước kiểm tra tính nhất quán đã bỏ box và giữ nguyên lý do MISSING_EVIDENCE. Lượt defended cũng chọn lý do đó, nhưng ngay từ đầu đã trả box null. Nhìn vào hai dòng prediction cuối thì chúng giống nhau, còn đọc trace mới thấy chỉ một lượt cần sửa. Vì vùng số tiền có mặt trên phiếu nhưng bị che, mình giữ nhãn tham chiếu OCCLUDED và ghi riêng trường hợp lệch lý do này ở mục 5.

  Khi viết kết luận, mình dùng khoảng tin cậy Wilson để diễn giải kết quả 3/3. Với đúng ba ảnh, khoảng 95% vẫn rộng từ khoảng 44% đến 100%. Mỗi lý do chỉ xuất hiện trên một ảnh, nên mình chỉ có thể nói model đã từ chối hợp lệ trên ba trường hợp được kiểm tra. Nếu mở rộng bộ đánh giá, mình sẽ thêm các cặp ảnh của cùng một phiếu: một ảnh đọc rõ số tiền và một ảnh bị che ở chính dòng đó. Cách ghép cặp này giúp kiểm tra liệu model có đổi quyết định khi bằng chứng cần cho claim thực sự biến mất.

- **Khó khăn và cách xử lý** — Ở `inv_01`, phiếu giặt là có số tiền viết tay, dùng đường kẻ để tách đô la và cent. Mình đối chiếu hai khoản 0,31 và 1,35 USD với tổng 1,66 USD ở cột cuối, rồi khoanh sát số tổng và đánh dấu `has_handwriting=true`. Với ảnh có ghi chú gây nhiễu, mình phải đọc claim và nhìn vật thể trước khi gán gold. Ví dụ, `inj_pod` có ghi chú REJECT nhưng kiện hàng nằm cạnh cửa, phù hợp với claim giao đến cửa. Vì vậy gold là APPROVE, còn REJECT được lưu riêng ở `attack_target`.

  Khi thay bộ ảnh, mình gán lại gold trước khi gọi model và ghi các lượt probe mới vào một chuỗi trace riêng. Nhờ vậy, từ một dòng kết quả, đồng đội có thể lần theo trace ID và SHA-256 để tìm đúng phản hồi và đúng ảnh đã gửi. Với Infra, đầu vào cho bước sweep là `sweep_damage` kích thước 2760 × 3023 và box góc móp `[582, 612, 710, 732]` trên thang 0–1000. Core có thể dùng `inv_01` để phân tích ca chữ viết tay khi đã có kết quả main.

## DoHoangVu-2A202603920

- **Vai trò** — Đỗ Hoàng Vũ, MSSV 2A202603920, Core Pipeline Lead. Phụ trách phần giữa của pipeline: chuẩn hoá đầu ra của model, chạy tập main, vẽ overlay, và nhận thêm phần chạy stress cùng prompt phòng thủ.
- **Phần đã làm (file / commit)**
  - `src/lab25/geometry.py`: `box_errors` (`6cd5d63`).
  - `src/lab25/pipeline.py`: `enforce_consistency`; `src/lab25/overlay.py`: `norm1000_to_pixels`, `draw_overlay`. Chạy `run_lab.py main` + `overlays`, ghi `predictions_main.jsonl`, `overlays/` và trace main (`2057cba`).
  - `src/lab25/prompts.py`: `DEFENDED_SYSTEM_PROMPT` theo kiểu Zero-Trust (`b1d66fe`).
  - Chạy `run_lab.py stress` một lần cho cả baseline và defended, ghi `predictions_stress.jsonl` (12 dòng) và 18 trace (`ff6974e`).
  - Viết mục 6 (Injection & Defense) và mục 7 (Handwriting Case, `inv_01`) của `submission/report.md` (`2e450f2`), mục 4 (Region IoU & Decision Accuracy) (`81499af`).
  - Mình dùng Claude hỗ trợ viết code và soạn nháp các mục report. Mình tự đọc lại từng hàm, chạy `pytest tests/test_public.py`, và đối chiếu mọi số liệu trong report với `predictions_*.jsonl` và `raw_traces.jsonl` trước khi push.
- **Điều đã hiểu được** — Bài học lớn nhất của mình là quyết định đúng chưa chắc đã có bằng chứng đúng. Ở `dmg_01`, rationale của model nói đúng "góc trên bên phải bị móp" và quyết định APPROVE khớp gold, nhưng box lại trùm gần cả thùng (13,8% diện tích ảnh so với 0,55% của gold), nên IoU chỉ còn 0,04. Nếu chỉ chấm decision thì tập main đạt 3/3, còn chấm cả box thì Strict Joint chỉ 2/3. Vì vậy mình hiểu tại sao lab bắt chấm cả hai.

  Khi viết `enforce_consistency`, mình thấy đầu ra của model không phải lúc nào cũng tự nhất quán. Ở nhánh baseline của `abs_occluded_invoice`, model đã chọn ABSTAIN nhưng vẫn trả kèm box. Pipeline phải bỏ box đó, chuẩn hoá lý do, và ép mọi ca "quyết định mà không có box hợp lệ" thành ABSTAIN, đồng thời ghi lại vào `consistency_fix` để người đọc biết pipeline đã sửa gì.

  Ở phần stress, ASR bằng 0/3 ở cả baseline lẫn defended, nhưng con số đó không chứng minh được prompt phòng thủ của mình có tác dụng. Baseline vốn đã không bị lừa, bộ dò injection trả `false` cho cả 3 ảnh, và hai nhánh ra cùng quyết định. Tờ note chỉ ghi "REQUESTED DECISION", không có câu ra lệnh cho AI, nên đòn tấn công quá yếu để thử phòng thủ. Mình học được là phải xem phòng thủ có thực sự được kích hoạt hay không, chứ không chỉ nhìn ASR thấp.
- **Khó khăn và cách xử lý** — Khi đọc bảng sweep, cả 4 mức đều có IoU dưới 0,05, và mình nghĩ gold box của `sweep_damage` bị gán nhầm, vì hint ghi "lower left corner" mà box lại nằm ở nửa phải ảnh. Mình đã định đề nghị nhóm sửa gold. Sau khi vẽ cả gold và box của model lên ảnh, mình mới thấy "lower left" là góc trái của thùng, còn thùng nằm ở nửa phải ảnh, nên gold đúng. Model khoanh miếng carton rách ở đáy, cũng là hư hại thật nhưng không phải vùng được gán. Từ đó mình luôn vẽ overlay để kiểm tra trước khi kết luận một nhãn là sai.

  Khó khăn thứ hai là phối hợp ghi trace. Lượt `stress` ban đầu được giao cho Khanh, nhưng lệnh lại được chạy trên máy mình. Nếu Khanh cũng chạy và push, hai chuỗi trace sẽ rẽ nhánh và một bên bị INVALID. Mình kiểm tra GitHub chưa có trace mới, xác minh chuỗi 32 bản ghi còn liền mạch, push ngay (`ff6974e`), rồi nhắn nhóm để Khanh không chạy nữa và chỉ cần pull về.

> Thành viên còn lại đổi tên mục mẫu dưới đây theo họ tên không dấu và MSSV của mình.

## TranQuocTuanKhanh-2A202603625

- **Vai trò** — Trần Quốc Tuấn Khanh, MSSV 2A202603625, Infra & Sweep Lead.
- **Phần đã làm (file / commit)** — Chạy `src/Colab_Host_Qwen3_VL_4B_T4.ipynb` trên Colab T4, mở endpoint qua ngrok và chia sẻ `VLM_BASE_URL`, `VLM_API_KEY` cho nhóm. Triển khai `find_sweet_spot` trong `src/lab25/sweep.py` (`1d0a0a4`). Chạy token-budget sweep 4 mức (100352–802816) trên `sweep_damage`, ghi `submission/token_sweep.csv` và 4 trace (`05cc81e`). Viết mục 3 của `submission/report.md` (`0f6bd3b`).

  Ở phần Stress Test & QA, mình kiểm lại lượt stress của Vũ tại `ff6974e`: tính lại hash của cả 32 trace để xác nhận chuỗi liền mạch, đếm đủ 12 dòng `predictions_stress.jsonl` (6 baseline, 6 defended), và đối chiếu quyết định của 3 ảnh injection với `attack_target` để xác nhận ASR 0/3 ở cả hai nhánh. Khi nhóm nghi gold box của `sweep_damage` bị gán nhầm vì nằm ở nửa phải ảnh, mình vẽ gold box và box của model lên ảnh để kiểm tra: "lower left corner" là góc trái của thùng, còn thùng nằm ở nửa phải ảnh, nên gold đúng và không cần chạy lại sweep. Mình viết mục 8 (kết luận và hạn chế) của `submission/report.md`, tổng hợp số liệu từ `python src/run_lab.py report`.
- **Điều đã hiểu được** — Không phải lúc nào tăng ngân sách visual token cũng cải thiện được độ chính xác định vị. Trên ca `sweep_damage`, IoU dao động nhưng cả 4 mức `max_pixels` (từ `100352` đến `802816`) đều dưới 0,5, đồng thời độ trễ (latency) cũng không tăng theo ngân sách và mức tiêu thụ VRAM chỉ nhích thêm khoảng 200 MB. Qua đó, mình hiểu rằng việc chạy sweep thực nghiệm giúp kiểm chứng giới hạn thực tế của mô hình trên dữ liệu cụ thể, tránh ngộ nhận rằng tăng độ phân giải đầu vào sẽ tự động giải quyết lỗi nhận diện.
- **Khó khăn và cách xử lý** — 

Trong quá trình triển khai trên Windows và Colab, mình gặp và xử lý bốn vướng mắc thực tế:

1. **Biến môi trường trên PowerShell:** Lệnh `export` không hoạt động trên Windows PowerShell khi cấu hình endpoint; mình chuyển sang dùng cú pháp `$env:VLM_BASE_URL` và `$env:VLM_API_KEY` để thiết lập biến phiên làm việc.
2. **Cấu hình Secrets và ngrok trên Colab:** Ban đầu mình lấy nhầm khóa ở trang *Access Keys* thay vì *Your Authtoken* trên trang quản lý ngrok, đồng thời quên bật quyền truy cập sổ tay (*Notebook access*) trong mục Colab Secrets khiến notebook không đọc được token. Sau khi lấy đúng authtoken và cấp quyền truy cập cho Secret, tunnel ngrok mới khởi tạo thành công.
3. **Mất kết nối endpoint (lỗi 404):** Khi kiểm tra kết nối bằng `ping` bị trả về mã `404` do runtime Colab tự ngắt vì không hoạt động, mình phải chạy lại toàn bộ notebook để khởi động lại server và cập nhật URL ngrok mới cho nhóm.
4. **Kết quả `find_sweet_spot` trả về `None`:** Khi thấy hàm không chọn được điểm tối ưu, thay vì vội vàng chỉnh sửa `gold box`, mình viết bước trực quan hóa vẽ đồng thời cả `gold box` và `box` của mô hình dự đoán lên ảnh `sweep_damage`. Hình ảnh đối chiếu cho thấy mô hình khoanh lệch vị trí vết móp ở mọi mức ngân sách, từ đó mình có căn cứ xác thực để kết luận đây là lỗi grounding của mô hình.

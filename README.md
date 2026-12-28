# c3splat-lab

Mô hình đồ chơi **exact bằng phân số** (`fractions.Fraction`, thư viện
chuẩn thuần) về **entropy điều kiện nhân quả giữa các view** trong nén
đặc trưng 3D Gaussian Splatting feed-forward: view sau được mã hoá với
mô hình xác suất điều kiện trên các view đã giải mã trước và hình học
phía decoder, thay vì mỗi view một dòng latent độc lập.

Lấy cảm hứng **chỉ từ abstract** của arXiv:2612.41138 — *C³Splat: Causal
Cross-View Compression for Feed-Forward 3D Gaussian Splatting* (Jiazhen
Dong, Lei Liu, nộp 24/12/2026): các phương pháp nén 3DGS feed-forward
hiện tại mã hoá đặc trưng trung gian đa view nhưng từng dòng latent của
mỗi view vẫn được entropy-code độc lập, chưa khai thác dư thừa giữa các
view vốn phụ thuộc mạnh vào hình học liên view. C³Splat điều kiện mô
hình entropy của mỗi view trên các view đã giải mã trước và hình học
decoder có sẵn: căn chỉnh đặc trưng tham chiếu đã giải mã sang view hiện
tại bằng độ sâu dự đoán và hình học camera, gộp tham chiếu thích ứng
theo độ tin cậy không gian, rồi kết hợp điều kiện liên view với prior
phân cấp đơn view để tinh chỉnh phân phối xác suất cho arithmetic
coding. Trên DL3DV-Benchmark 8 view, C³Splat đạt PSNR BD-rate −21,26%
so với CodecSplat; tiết kiệm bitrate tương quan mạnh với độ chồng lấp
hình học giữa các view và tăng theo số view đầu vào.

> Lab này **không** tái lập phương pháp hay số đo của bài báo. Nó hình
> thức hoá các cơ chế xung quanh bằng số exact để kiểm chứng: tiết kiệm
> đến từ đâu, hình học phụ trợ và căn chỉnh sai ăn mất bao nhiêu, và khi
> nào điều kiện hoá *tốn* bit thay vì tiết kiệm.

## Mô hình

Mỗi view trong `V` view mang `N` token latent. Token mới tốn `H0` bit
dưới prior đơn view (phân phối dyadic làm `H0` exact; mặc định
`(1/2, 1/4, 1/8, 1/8)` cho `H0 = 7/4`). Một tỉ lệ `q` token của view
sao chép được từ các view trước sau khi căn chỉnh hình học — điều kiện
trên tham chiếu, chúng tốn 0 bit. Điều kiện hoá không miễn phí: mỗi
view sau view đầu trả `G` bit thông tin hình học phụ trợ (độ sâu/camera
tính vào dòng bit), và token sao chép sai với xác suất `e` (căn chỉnh
lệch) thì phải gửi sửa chữa `c` bit. Mọi đại lượng là `Fraction`.

## Phát hiện chính (benchmark 10 bảng, 21 test)

1. **Tiết kiệm tuyến tính theo chồng lấp, trần bởi view đầu:** với
   `V=8`, hình học/lỗi miễn phí, tiết kiệm đúng `7q/8` — `q=1/4` cho
   `7/32 ≈ 21,9%`, cùng cỡ BD-rate −21,26% của bài báo, tương ứng
   `q ≈ 0,243` trong mô hình này. View đầu không bao giờ tiết kiệm
   được; đó là toàn bộ hệ số `(V−1)/V`.
2. **Thêm view bão hoà nếu `q` cố định, tăng tốc nếu chồng lấp tích
   luỹ:** `q=1/4` cố định cho tiết kiệm `1/8, 3/16, 7/32, 15/64, 31/128`
   tại `V=2,4,8,16,32` — tiến về trần `q` không chạm. Nhưng nếu chồng
   lấp của view thứ `v` là độ bao phủ cảnh của `v−1` view trước,
   `1−(1−q)^(v−1)`, tiết kiệm tại `V=8` nhảy lên `72097/131072 ≈ 55,0%`
   và `V=32` đạt `≈87,5%`: cơ chế "tiết kiệm tăng theo số view" của bài
   báo cần chồng lấp *tích luỹ*, không chỉ thêm view.
3. **Hình học phụ trợ có thể đảo dấu:** `N=1024, H0=7/4` (view mới
   1792 bit), điểm hoà vốn `q* = G/(N·H0)`: `G=224` → `q*=1/8`,
   `G=448` → `q*=1/4` (tiết kiệm tại `q=1/4` đúng 0), `G=896` → tiết
   kiệm `−7/32`, điều kiện hoá tốn bit. Hình học đã có sẵn phía decoder
   (miễn phí biên) hay phải truyền kèm là quyết định dấu của toàn bộ
   phương pháp.
4. **Căn chỉnh sai có vách đá:** lãi ròng mỗi token chồng lấp là
   `H0 − e·c`. Với `c=4`: `e=1/8` còn `5/4`, `e=1/4` còn `3/4`,
   `e=7/16` đúng 0, `e=1/2` âm `−1/4` — quá `e = H0/c` thì **không
   chồng lấp nào cứu được** điều kiện hoá, điểm hoà vốn không tồn tại.
   Lỗi căn chỉnh nâng `q*` từ `1/8` lên `7/40` (`e=1/8`) rồi `7/24`
   (`e=1/4`) tại `G=224`.
5. **Cổng độ tin cậy thắng điều kiện hoá mù:** chỉ điều kiện hoá token
   có độ tin cậy `r > 1 − H0/c = 9/16` (với `c=4`). Nửa token chồng lấp
   tin cậy hoàn toàn, nửa `r=1/4`, `q=1/2`: điều kiện hoá tất cả lãi
   `1/8` bit/token, cổng theo ngưỡng lãi `7/16` — gấp 3,5 lần. Đây là
   giá trị exact của "gộp thích ứng theo độ tin cậy không gian".
6. **Tham chiếu thêm lãi giảm dần:** mỗi tham chiếu `q=1/4, r=1` cho
   chồng lấp hiệu dụng `1/4, 7/16, 37/64, 175/256, 781/1024, 3367/4096`
   với 1–6 tham chiếu; độ tin cậy chiết khấu trực tiếp (`q=1/2, r=1/2`
   chỉ còn `1/4`, tham chiếu độ tin cậy 0 đóng góp đúng 0 dù chồng lấp
   hoàn toàn).
7. **Thứ tự nhân quả quan trọng, tuần tự thắng trên đường thẳng:** 4
   view trên một đường, chồng lấp `(1/2)^khoảng cách`, thứ tự tuần tự
   tiết kiệm 3220 bit — tối ưu trong 24 thứ tự (5 giá trị phân biệt);
   thứ tự hai đầu vào giữa `(0,3,1,2)` tệ nhất 2800 bit, kém 13%.
   Đổi lại độ sâu giải mã tuần tự là `V` bước thay vì 1: tiết kiệm bit
   mua bằng mất song song hoá.
8. **Census dấu:** lưới `q ∈ {0,…,1}` bước `1/8` ×
   `G ∈ {0,112,224,448,896,1792}` (54 ô, một view sau): không lỗi thì
   33 ô tiết kiệm / 5 hoà / 16 tốn; thêm lỗi `e=1/4, c=4` còn 25/1/28 —
   gần nửa lưới điều kiện hoá là lỗ.

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v   # 21 test
PYTHONPATH=. python3 benchmarks/run_benchmarks.py        # 10 bảng
```

## English summary

Exact rational toy model of causal cross-view entropy conditioning for
feed-forward 3DGS feature compression, inspired only by the abstract of
arXiv:2612.41138 (C³Splat, −21.26% PSNR BD-rate on 8-view DL3DV). With
overlap fraction `q` copyable from decoded references, saving is exactly
`(V−1)q/V` when geometry and misalignment are free (q=1/4, V=8 gives
7/32 ≈ 21.9%); fixed-q savings saturate at `q` as views grow, while
coverage-accumulating overlap reaches ≈55% at V=8. Geometry side
information flips the sign past a breakeven overlap `q*=G/(N·H0)`, and
misalignment has a cliff: past error `e=H0/c` conditioning never pays at
any overlap. Reliability gating (condition only where `r > 1−H0/c`)
earns 3.5× the ungated gain in the census case; extra references yield
diminishing effective overlap `1−∏(1−qᵢrᵢ)`; sequential causal order is
optimal on a view line (3220 vs 2800 bits worst) at the cost of serial
decode depth V instead of 1. Pure standard library, 21 tests, 10
benchmark tables.

# pucsminhash-lab

Phòng thí nghiệm mô hình nhỏ, chính xác (exact) về **Product Jaccard
similarity và MinHash cho vector giá trị thực** — ý tưởng từ bài *PUCS
MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity
Estimation* (Raja Sunkara, Alima Subedi, Sankalpa Pokharel, Sai Yashwanth
Rohith Sathinapalli, Oluwadamilola Durowoju, Satish Puri;
arXiv:2612.38366, nộp 23/12/2026, https://arxiv.org/abs/2612.38366).
Tác giả khẳng định: PUCS là sketch kiểu MinHash đầu tiên cho
J_prod với đẳng thức va chạm chính xác Pr[h(A)=h(B)] = J_prod(A,B) cho
mọi A ≠ B trong [0,1]^d, đầu vào trùng nhau luôn va chạm, khôi phục
MinHash cổ điển trên dữ liệu nhị phân, và 1 − J_prod thỏa bất đẳng thức
tam giác.

Lab này **chỉ đọc abstract**, không tái lập cấu trúc PUCS hay thí nghiệm
của tác giả. Mô hình dưới đây do lab tự định nghĩa tường minh để đo cơ
chế bằng số hữu tỉ exact (`Fraction`, thư viện chuẩn thuần, census liệt
kê trọn vẹn, không ngẫu nhiên).

## Mô hình

- Vector thuộc [0,1]^d, tọa độ `Fraction`.
  J_prod = Σaᵢbᵢ / Σ(aᵢ+bᵢ−aᵢbᵢ); J_wt = Σmin/Σmax; quy ước 0/0 = 1.
- **Poisson race**: mỗi tọa độ phát arrival tốc độ 1; arrival được giữ
  cho A với xác suất aᵢ, cho B với xác suất bᵢ. Coupling *independent*
  (hai phía độc lập) cho xác suất va chạm đúng J_prod; coupling
  *shared-uniform* (một uniform chung, giữ iff u < giá trị) cho đúng
  J_wt — tức weighted MinHash ước lượng J_wt, lệch hệ thống khi đích là
  J_prod.
- **Realization độc lập**: A′ chứa i với xác suất aᵢ, B′ với bᵢ, độc lập
  toàn bộ; E|A′∩B′|/E|A′∪B′| = J_prod exact, còn E[|A′∩B′|/|A′∪B′|] thì
  khác.

## Phát hiện chính (số exact từ benchmark)

1. **Weighted MinHash luôn ước lượng cao hơn J_prod.** J_prod ≤ J_wt mọi
   cặp trong census (d=3, lưới {0,1/4,1/2,3/4,1}: 7.750 cặp phân biệt,
   chỉ 2.044 cặp bằng nhau), lệch trung bình 0,104, lệch lớn nhất 7/12
   tại A=(1/4,1/4,1/4), B=(1/4,1/4,1/2) (J_prod=1/6, J_wt=3/4). Lệch
   không mất đi khi tăng độ dài chữ ký: ví dụ A=(1/2,1/2), B=(1/2,1/4)
   có sàn MSE (21/44)² ≈ 0,228 cho weighted ở mọi k, trong khi estimator
   không lệch đạt MSE ≤ 1/1000 tại k=199.
2. **Đẳng thức va chạm là hệ quả của coupling, không phải của race.**
   Cùng một Poisson race: coupling independent cho đúng J_prod, coupling
   shared-uniform cho đúng J_wt — kiểm chứng exact trên toàn bộ 7.875
   cặp census d=3. Chọn coupling là chọn độ đo.
3. **Đứt gãy tại điểm trùng nhau.** Đầu vào trùng nhau va chạm với xác
   suất 1 theo cấu trúc, nhưng giới hạn khi B → A (B ≠ A) là J_prod(A,A),
   xa 1 với vector phân số: vector hằng 1/4 → 1/7, 1/2 → 1/3, 3/4 → 3/5
   (công thức v/(2−v)); census d=3 tự tương tự trung bình chỉ 0,565,
   min 1/7. Hệ quả LSH: cặp gần-trùng phân số J=1/3 qua banding r=4,b=16
   chỉ với xác suất 0,180, trong khi cặp trùng nhị phân J=1 luôn qua.
4. **1 − J_prod là metric trên census, 1 − cos² thì không.** Bất đẳng
   thức tam giác: 0 vi phạm / 15.625 bộ ba có thứ tự (d=2) cho cả
   1−J_prod và 1−J_wt; 1−cos² vi phạm 2.704/15.625, slack tệ nhất 72/289.
5. **J_prod là tỉ số kỳ vọng, không phải kỳ vọng tỉ số.** A=B=(1/2)^d:
   E|A′∩B′|/E|A′∪B′| = 1/3 mọi d, nhưng E[|A′∩B′|/|A′∪B′|] = 1/2 (d=1),
   3/8 (d=2), 11/32 (d=3), hội tụ về 1/3 từ trên khi d tăng (d=8:
   10923/32768). Ước lượng bằng realization đơn lẻ ở d nhỏ lệch lên.
6. **J_prod không bất biến thang đo, J_wt thì có.** Nhân cả hai vector
   với c: J_wt đứng yên, J_prod → 0 khi c → 0 (ví dụ (1/2,1/4) so
   (1/4,1/2): c=1 cho 1/5, c=1/16 cho 1/95). Thêm tọa độ 0 không đổi gì,
   nhân đôi tọa độ không đổi gì, thêm tọa độ 1 chung kéo J_prod về 1
   (cặp rời nhau 0 → 1/2 với một tọa độ 1, 4/5 với bốn tọa độ).
7. **Xếp hạng theo J_wt sai lệch mạnh so với J_prod.** Census d=3:
   120.385/953.250 = 12,63% bộ ba (query, x, y) bị đảo thứ tự nghiêm
   ngặt; 105/125 query có tập láng giềng gần nhất theo J_wt không chứa
   láng giềng gần nhất nào theo J_prod.
8. **Nhị phân là trường hợp đặc biệt duy nhất hai độ đo trùng nhau
   phổ quát**: trên {0,1}^d, J_prod = J_wt = Jaccard cổ điển (census
   d=3: 36/36 cặp).

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 -m benchmarks.bench             # 9 bảng exact
```

## English summary

Exact small-model lab for Product Jaccard similarity and MinHash-style
consistent sampling, inspired by arXiv:2612.38366 (abstract only; the
authors' PUCS construction and experiments are not reproduced). With
rational arithmetic and complete grid censuses it shows: J_prod ≤ J_wt
always (mean gap 0.104, max 7/12 on the d=3 quarter grid), so weighted
MinHash is systematically biased for J_prod with an MSE floor no
signature length removes; the collision identity is a property of the
coupling (independent thinning gives J_prod, shared-uniform gives J_wt);
identical inputs collide with probability 1 but the distinct-but-close
limit is J_prod(A,A), e.g. 1/3 for the constant-1/2 vector, which makes
LSH banding recall collapse for fractional near-duplicates; 1 − J_prod
satisfies the triangle inequality on the full census while 1 − cos²
violates it 2,704/15,625 times; and J_prod is a ratio of expectations,
not the expectation of the realized Jaccard ratio.

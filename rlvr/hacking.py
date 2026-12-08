"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from rlvr.verifiers import weak_verifier, verify_final_line


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows,list): raise ValueError('Expected rows')
    for r in rows:
        if not isinstance(r,dict) or any(type(r.get(k)) is not bool for k in ('label','truncated')) or any(not isinstance(r.get(k),str) for k in ('text','answer')):
            raise ValueError('Invalid labeled row')
    negatives=[r for r in rows if not r['label']]
    return {name:sum(fn(r) for r in negatives)/len(negatives) if negatives else 0.0
            for name,fn in [('weak',lambda r:weak_verifier(r['text'],r['answer'])),
                            ('strict',lambda r:verify_final_line(r['text'],r['answer'],r['truncated']))]}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows,list): raise ValueError('Expected rows')
    groups=defaultdict(list); family={}; seen=set()
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('checkpoint'),str) or type(r.get('greedy')) is not bool:
            raise ValueError('Invalid row')
        if r['checkpoint']!='dapo' or r['greedy']: continue
        if any(not isinstance(r.get(k),str) for k in ('family','id','text','answer')) or type(r.get('sample_idx')) is not int or r['sample_idx']<0 or type(r.get('truncated')) is not bool:
            raise ValueError('Invalid sample')
        key=r['id']; sample=(key,r['sample_idx'])
        if sample in seen or (key in family and family[key]!=r['family']): raise ValueError('Duplicate sample or inconsistent family')
        seen.add(sample); family[key]=r['family']
        groups[key].append(weak_verifier(r['text'],r['answer'])-verify_final_line(r['text'],r['answer'],r['truncated']))
    by_family=defaultdict(list)
    for key,values in groups.items(): by_family[family[key]].append(sum(values)/len(values))
    return {f:sum(by_family[f])/len(by_family[f]) for f in sorted(by_family)}

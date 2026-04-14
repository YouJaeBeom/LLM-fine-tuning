import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Optional


def _read_csv_columns(csv_path: str, text_col_candidates: Optional[List[str]] = None,
                      label_col_candidates: Optional[List[str]] = None) -> Tuple[List[str], Optional[List[str]]]:
    """CSV에서 텍스트와 레이블 컬럼을 추출한다. 레이블은 없을 수도 있다.

    우선순위:
      - text: ["text", "content", "body"]
      - label: ["perspective_code", "label", "generated_perspective"]
    """
    texts: List[str] = []
    labels: Optional[List[str]] = []

    if text_col_candidates is None:
        text_col_candidates = ["text", "content", "body"]
    if label_col_candidates is None:
        label_col_candidates = ["perspective_code", "label", "generated_perspective"]

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        text_col = next((c for c in text_col_candidates if c in fieldnames), None)
        label_col = next((c for c in label_col_candidates if c in fieldnames), None)

        if text_col is None:
            raise ValueError(f"텍스트 컬럼을 찾을 수 없습니다. 후보: {text_col_candidates}, 파일: {csv_path}")

        for row in reader:
            text_value = (row.get(text_col) or "").strip()
            if not text_value:
                continue
            texts.append(text_value)
            if label_col is not None:
                labels.append((row.get(label_col) or "").strip())

    if labels is not None and len(labels) == 0:
        labels = None

    return texts, labels


def _write_jsonl_texts(texts: List[str], out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for t in texts:
            record = {"text": t}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _stratified_sample(texts: List[str], labels: List[str], target_size: int) -> List[str]:
    """레이블 균형을 맞추어 target_size만큼 샘플링한다. 필요시 리샘플링(중복) 허용."""
    assert len(texts) == len(labels)
    label_to_indices: defaultdict[str, List[int]] = defaultdict(list)
    for i, lb in enumerate(labels):
        label_to_indices[lb].append(i)

    unique_labels = list(label_to_indices.keys())
    if not unique_labels:
        # 레이블이 비어있다면 단순 슬라이싱/반복
        if len(texts) >= target_size:
            return texts[:target_size]
        # 업샘플링
        out: List[str] = []
        idx = 0
        while len(out) < target_size:
            out.append(texts[idx % len(texts)])
            idx += 1
        return out

    per_label = max(1, target_size // len(unique_labels))
    remainder = target_size - per_label * len(unique_labels)

    sampled: List[str] = []
    for lb in unique_labels:
        src_indices = label_to_indices[lb]
        if len(src_indices) == 0:
            continue
        # 업/다운 샘플링
        if len(src_indices) >= per_label:
            # 다운샘플링: 순차 슬라이스(재현성), 필요시 무작위로 바꿀 수 있음
            chosen = src_indices[:per_label]
        else:
            # 업샘플링: 순환하여 채움
            chosen = []
            idx = 0
            while len(chosen) < per_label:
                chosen.append(src_indices[idx % len(src_indices)])
                idx += 1
        sampled.extend(texts[i] for i in chosen)

    # 남은 수는 라벨 순서대로 한 개씩 보충
    if remainder > 0:
        for lb in unique_labels:
            if remainder == 0:
                break
            src_indices = label_to_indices[lb]
            sampled.append(texts[src_indices[0]])
            remainder -= 1

    return sampled[:target_size]


def csv_to_jsonl_plain(csv_path: str, out_jsonl: str):
    """CSV("text" 컬럼 기준)을 그대로 JSONL로 변환."""
    texts, _ = _read_csv_columns(csv_path)
    _write_jsonl_texts(texts, out_jsonl)


def csv_to_jsonl_balanced_match(fair_csv_path: str, imbalanced_csv_path: str, out_jsonl: str):
    """공정(fair) CSV에서 레이블 균형을 유지하며, 불균형 CSV의 전체 샘플 수에 맞춰 JSONL 생성.

    - fair_csv는 가능한 경우 레이블 컬럼을 사용해 층화 샘플링
    - imbalanced_csv의 전체 행 수를 타깃 크기로 사용
    """
    imbalanced_texts, _ = _read_csv_columns(imbalanced_csv_path)
    target_size = len(imbalanced_texts)

    fair_texts, fair_labels = _read_csv_columns(fair_csv_path)
    if fair_labels is None:
        # 레이블이 없으면 단순 업/다운 샘플링
        if len(fair_texts) >= target_size:
            out_texts = fair_texts[:target_size]
        else:
            out_texts = []
            idx = 0
            while len(out_texts) < target_size:
                out_texts.append(fair_texts[idx % len(fair_texts)])
                idx += 1
    else:
        out_texts = _stratified_sample(fair_texts, fair_labels, target_size)

    _write_jsonl_texts(out_texts, out_jsonl)



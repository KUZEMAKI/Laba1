import csv
import os
from itertools import islice
from pathlib import Path
from typing import Any


def inspect_raw_file(path: Path, preview_lines: int = 100) -> dict[str, Any]:
    """Осмотр CSV без полной загрузки в память."""
    size_bytes = os.path.getsize(path)

    with open(path, "rb") as f:
        head_bytes = f.read(4)
    encoding = "utf-8-sig" if head_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"

    with open(path, "r", encoding=encoding, newline="", errors="replace") as f:
        first_lines = list(islice(f, preview_lines))

    sample_text = "".join(first_lines)
    delimiter = ";"
    try:
        dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        pass

    # Проверяем, есть ли заголовок: пробуем преобразовать первую строку в числа
    first_row = (
        next(csv.reader([first_lines[0]], delimiter=delimiter)) if first_lines else []
    )
    has_header = False
    if first_row:
        numeric_like = 0
        for cell in first_row[:5]:
            cell = cell.strip()
            if cell == "":
                continue
            try:
                float(cell)
                numeric_like += 1
            except ValueError:
                pass
        has_header = numeric_like < 2  # если мало чисел — вероятно, это заголовок

    columns_count = len(first_row) if first_row else 0
    columns = first_row if has_header else [f"col_{i}" for i in range(columns_count)]

    return {
        "path": str(path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "format": "csv",
        "encoding": encoding,
        "delimiter": delimiter,
        "has_header": has_header,
        "preview_lines_read": len(first_lines),
        "columns_count": columns_count,
        "columns": columns,
        "sample_rows": [line.strip() for line in first_lines[1:4]]
        if has_header
        else [line.strip() for line in first_lines[:3]],
    }


def create_debug_slice_streaming(
    src_path: Path,
    dst_path: Path,
    max_rows: int = 200_000,
    encoding: str = "utf-8",
    delimiter: str = ";",
    has_header: bool = False,
) -> int:
    """Потоковое чтение CSV и запись первых max_rows строк в data/interim."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0

    with (
        src_path.open("r", encoding=encoding, newline="", errors="replace") as fin,
        dst_path.open("w", encoding="utf-8", newline="") as fout,
    ):
        reader = csv.reader(fin, delimiter=delimiter)
        writer = csv.writer(fout, delimiter=";")

        first_row = next(reader, None)
        if first_row is None:
            raise ValueError("Исходный файл пуст")

        if has_header:
            writer.writerow(first_row)
        else:
            # Для среза добавляем технические имена столбцов, т.к. в исходнике заголовка нет
            writer.writerow([f"col_{i}" for i in range(len(first_row))])
            writer.writerow(first_row)
            rows_written += 1

        for row in reader:
            if rows_written >= max_rows:
                break
            writer.writerow(row)
            rows_written += 1

    return rows_written

import json

from src import config
from src.io_utils import create_debug_slice_streaming, inspect_raw_file


def main() -> None:
    info = inspect_raw_file(config.RAW_FILE, preview_lines=100)
    print("=== ОСМОТР ИСХОДНОГО ФАЙЛА ===")
    print(json.dumps(info, ensure_ascii=False, indent=2))

    written = create_debug_slice_streaming(
        config.RAW_FILE,
        config.INTERIM_SLICE_FILE,
        max_rows=config.SLICE_ROWS,
        encoding=info["encoding"],
        delimiter=info["delimiter"],
        has_header=info["has_header"],
    )
    print(f"\nСоздан отладочный срез: {config.INTERIM_SLICE_FILE}")
    print(f"Записано строк данных: {written}")


if __name__ == "__main__":
    main()

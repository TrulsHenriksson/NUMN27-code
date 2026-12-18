from typing import Any


def debug_table_header(*headers: tuple[str, str], indent=""):
    first, *rest = [f"{header:{fmt}}" for header, fmt in headers]
    print(indent + first, *rest, sep=" | ", flush=True)
    first, *rest = ["-" * len(string) for string in (first, *rest)]
    print(indent + first, *rest, sep="-+-", flush=True)

def debug_table_row(*values: tuple[Any, str], indent=""):
    first, *rest = [f"{value:{fmt}}" for value, fmt in values]
    print(indent + first, *rest, sep=" | ", flush=True)

def debug_table_indent(*column_widths: int) -> str:
    return " | ".join(" " * width for width in column_widths)

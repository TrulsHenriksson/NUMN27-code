with open("output.txt") as file:
    lines = [line.replace("\x00", "") for line in file.readlines()]
    lines = [line for line in lines if line != "\n"]

table_starts = (i + 1 for i, line in enumerate(lines) if line == "------------+-----------------------\n")
table_ends = (i + 1 for i, line in enumerate(lines) if line.startswith(" 100.000000"))

for start, end in zip(table_starts, table_ends):
    linerange = lines[start + 1:end]
    avg = sum(int(s[-3:-1]) for s in linerange) / len(linerange)
    print(f"{avg:.1f}")
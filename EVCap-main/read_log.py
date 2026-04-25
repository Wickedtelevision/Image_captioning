with open('train_log.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open('error_details.txt', 'w', encoding='utf-8') as out:
    out.write(f"Total lines: {len(lines)}\n")
    for line in lines:
        out.write(line)

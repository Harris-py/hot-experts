import csv
import statistics

def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows

def numeric_columns(rows):
    cols = []
    for name in rows[0].keys():
        try:
            float(rows[0][name])
            cols.append(name)
        except ValueError:
            pass
    return cols

def column_stats(rows, name):
    values = [float(r[name]) for r in rows if r[name] != ""]
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }

def summarize(path):
    rows = load_rows(path)
    out = {}
    for name in numeric_columns(rows):
        out[name] = column_stats(rows, name)
    return out

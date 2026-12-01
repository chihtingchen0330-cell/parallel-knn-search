import argparse
import csv


def parse(path, tags):
    with open(path) as f:
        for line in f:
            if line.startswith("RESULT "):
                row = dict(kv.split("=", 1) for kv in line.split()[1:])
                row.update(tags)
                yield row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("logs", nargs="+")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--tag", action="append", default=[],
                   help="extra column, e.g. machine=mac")
    a = p.parse_args()

    tags = dict(t.split("=", 1) for t in a.tag)
    rows = [r for path in a.logs for r in parse(path, tags)]
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()

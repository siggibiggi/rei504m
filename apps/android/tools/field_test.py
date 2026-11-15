"""Field test: the app's DBH against a tape measure.

Reads trees.csv exported from the app; the tape value is taken from the note ("tape 23.5", in cm).
Prints, for both methods (live depth, walk around), the error against the tape.
Usage: python tools/field_test.py trees.csv
"""
import csv
import re
import statistics
import sys


def stats(errors):
    if not errors:
        return "no trees"
    a = [abs(e) for e in errors]
    return (f"{len(a)} trees  MAE {statistics.mean(a):.2f} cm  median {statistics.median(a):.2f}  "
            f"within 3 cm {100 * sum(x <= 3 for x in a) / len(a):.0f}%  bias {statistics.mean(errors):+.2f}")


def main(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    tape = {}
    for i, r in enumerate(rows):
        m = re.search(r"tape\s*([0-9]+(?:[.,][0-9]+)?)", r.get("note", ""), re.I)
        if m:
            tape[i] = float(m.group(1).replace(",", "."))
    print(f"{len(rows)} trees saved, {len(tape)} with a tape value")
    for key, name in (("dbh_live_cm", "live depth"), ("dbh_walk_cm", "walk around"), ("dbh_cm", "as saved")):
        errs = [float(rows[i][key]) - t for i, t in tape.items() if rows[i].get(key)]
        print(f"  {name:12s} {stats(errs)}")
    for i, t in tape.items():
        r = rows[i]
        print(f"  {r['time']}  tape {t:5.1f}  live {r.get('dbh_live_cm') or '-':>6}  walk {r.get('dbh_walk_cm') or '-':>6}"
              f"  ({r.get('walk_span_deg') or 0} deg)  {r['note']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trees.csv")

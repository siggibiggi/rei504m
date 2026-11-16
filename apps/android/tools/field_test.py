"""Field test: the app's DBH against a tape measure.

Reads trees.csv exported from the app; the tape value is taken from the note ("tape 23.5", in cm).
Prints the error against the tape (walk-around method, camera positions and photos, no depth), all trees and by
how far around the trunk the photos were taken, and of the quick one-photo estimate.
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
        if m and r.get("dbh_cm"):
            tape[i] = float(m.group(1).replace(",", "."))
    print(f"{len(rows)} trees saved, {len(tape)} with a tape value")
    errs = {i: float(rows[i]["dbh_cm"]) - t for i, t in tape.items()}
    print(f"  all            {stats(list(errs.values()))}")
    quick = [float(rows[i]["quick_dbh_cm"]) - t for i, t in tape.items() if rows[i].get("quick_dbh_cm")]
    print(f"  quick estimate {stats(quick)}  (one photo, distance model)")
    for low, high in ((30, 60), (60, 360)):
        part = [e for i, e in errs.items() if low <= float(rows[i].get("span_deg") or 0) < high]
        print(f"  {low} to {high} deg  {stats(part)}")
    for i, t in tape.items():
        r = rows[i]
        print(f"  {r['time']}  tape {t:5.1f}  app {r['dbh_cm']:>6}  ({r.get('span_deg') or 0} deg, "
              f"{r.get('places') or 0} places)  quick {r.get('quick_dbh_cm') or '-':>6}  {r['note']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trees.csv")

"""Print mean ZSL accuracy per held-out pair and per text source from results.csv.

Usage: python pairs_report.py [results.csv]
Shows which class pairs are easy/hard and whether a text source is systematically wrong on some pairs.
"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
acc = defaultdict(lambda: defaultdict(list))
tags = []
for r in csv.DictReader(open(path)):
    if r["tag"] not in tags:
        tags.append(r["tag"])
    acc[r["unseen_pair"]][r["tag"]].append(float(r["zsl_acc"]))

w = max(len(p) for p in acc) + 2
print("pair".ljust(w) + "".join(t[:14].rjust(16) for t in tags))
for pair in sorted(acc):
    print(pair.ljust(w) + "".join(f"{sum(acc[pair][t]) / len(acc[pair][t]) * 100:16.1f}" for t in tags))

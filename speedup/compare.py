"""Run pucs_baseline.py and pucs_sorted.py on the same vectors and compare.

Usage:
  python compare.py
"""
import pucs_baseline
import pucs_sorted

base = pucs_baseline.run_experiment()
fast = pucs_sorted.run_experiment(hasher_cls=pucs_sorted.PUCSHasher)

n = sum(len(hA) + len(hB) for hA, hB in base["hashes"])
same = sum(a == b for pb, pf in zip(base["hashes"], fast["hashes"])
           for hb, hf in zip(pb, pf) for a, b in zip(hb, hf))
print(f"\nidentical hashes: {same}/{n}")
print(f"arrivals checked: {base['checks'] / fast['checks']:.1f}x fewer")
print(f"hashing time:     {base['secs'] / fast['secs']:.1f}x faster")

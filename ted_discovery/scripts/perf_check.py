"""Cold-start and recommendation latency of the engine layer (no browser). Run: TED_PROJECT_ROOT=... python scripts/perf_check.py"""
import os, sys, time, statistics, resource
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
t0 = time.perf_counter()
import data_access as da, recommend as R
t1 = time.perf_counter(); store = da.get_store(); t2 = time.perf_counter()
print(f"import modules: {t1-t0:.2f}s   load store (data + matrices + vectorizers): {t2-t1:.2f}s")
df = store.df
ids = [int(df.iloc[i]["talk_id"]) for i in (0, 50, 500, 1500)]
specs = {"liked talk": lambda i: R.QuerySpec(liked_ids=[ids[i % 4]], k=6), "tags": lambda i: R.QuerySpec(tags=["science", "education"], k=6),
         "phrase": lambda i: R.QuerySpec(text="how habits shape our lives", k=6), "all three": lambda i: R.QuerySpec(liked_ids=[ids[i % 4]], tags=["science"], text="curiosity", k=12)}
for name, mk in specs.items():
    ts = []
    for i in range(12):
        s = time.perf_counter(); R.recommend(store, mk(i)); ts.append((time.perf_counter() - s) * 1000)
    print(f"{name:10s} median {statistics.median(ts):6.1f} ms   max {max(ts):6.1f} ms  (12 runs; first run includes warm-up)")
print(f"peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB")

"""Benchmark unchanged CPU index against fixed saved query embeddings, without training.
Save float32 embeddings from the existing e5 encoder as queries.npy (128-512 real queries).
No model, corpus, index precision or retrieval batch size is changed by this tool.
"""
import argparse
import json
import time
import faiss
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', required=True)
    p.add_argument('--queries', required=True)
    p.add_argument('--threads', type=int, nargs='+', default=[4, 8, 16, 32])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--topk', type=int, default=3)
    args = p.parse_args()
    if min(args.threads) < 1 or args.repeats < 1 or args.topk < 1:
        p.error('threads, repeats and topk must be positive')
    q = np.ascontiguousarray(np.load(args.queries, allow_pickle=False), dtype=np.float32)
    index = faiss.read_index(args.index)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] != index.d or not np.isfinite(q).all():
        p.error('invalid query embeddings')
    reference = None
    for threads in args.threads:
        faiss.omp_set_num_threads(threads)
        index.search(q, args.topk)  # warm caches separately from measurements
        times = []
        ids_match = scores_match = True
        for _ in range(args.repeats):
            start = time.perf_counter()
            scores, ids = index.search(q, args.topk)
            times.append(time.perf_counter() - start)
            if reference is None:
                reference = (scores.copy(), ids.copy())
            ids_match &= np.array_equal(ids, reference[1])
            scores_match &= np.allclose(scores, reference[0], rtol=1e-5, atol=1e-6)
        print(json.dumps(dict(threads=threads, queries=len(q), seconds=times,
                              median_s=float(np.median(times)), ids_equal=bool(ids_match),
                              scores_close=bool(scores_match))), flush=True)


if __name__ == '__main__':
    main()

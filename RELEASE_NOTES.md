# ToucanDB 2.0.1 release notes

ToucanDB 2.0.1 is a focused maintenance release that makes persisted vector
records smaller and faster to process without changing the public API.

Highlights:

- compact version 3 payloads stop duplicating record fields already held by
  SQLite or the collection schema;
- existing version 2 payloads remain readable and need no bulk migration;
- FP32, FP16, and INT8 storage paths have explicit compatibility coverage; and
- pytest-asyncio fixture isolation is pinned so future defaults cannot change
  the suite silently.

On a controlled 50,000-vector, 16-dimension flat-index benchmark, the database
footprint fell from 34,397,388 to 26,932,868 bytes (21.7%). Across two runs on
the same machine, ingestion improved by 22–25% and median search latency by
18–28%. These are regression measurements, not universal performance claims;
workload, dimensions, index, hardware, encryption, and recall targets still
matter. The runs used macOS 26.7.2 on arm64, Python 3.12.16, NumPy 2.5.5,
FAISS CPU 1.16.1, LZ4 without encryption, 1,000-record batches, `k=10`, and
100 queries.

No API migration is required from 2.0.0. Keep the normal filesystem backup and
encryption key before upgrading a production database.

Created and maintained by **Pierre-Henry Soria** —
[website](https://pierrehenry.dev), [GitHub](https://github.com/pH-7), and
[LinkedIn](https://www.linkedin.com/in/ph7enry/).

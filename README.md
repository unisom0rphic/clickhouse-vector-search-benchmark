# ClickHouse Vector Search Benchmark

Reproducible benchmark for HNSW, QBit, and exact vector search on MoReVec Movies Large. The completed experiment ran on ClickHouse 26.8.44.3 over 551,155 BFloat16 vectors using L2 distance.

## Results

The main run recorded 2,832 measurements across 15 configurations, using 12 query vectors and two technical repeats per query and scenario. It covered top-10 and top-100 search, both unfiltered and with rating thresholds that retained approximately 1.34%, 10.96%, and 52.15% of the dataset.

The table shows top-10 results at 10.96% selectivity. Server latency p50 is the median across queries after averaging each query's two repeats. Read volume is the mean `read_bytes` reported by ClickHouse, in decimal MB.

| Method | Mean Recall@10 | p50 latency (ms) | Read volume (MB) |
| --- | ---: | ---: | ---: |
| Exact | 1.000 | 237.75 | 858.6 |
| QBit, 4 bits | 0.000 | 79.75 | 219.2 |
| QBit, 8 bits | 0.767 | 225.00 | 430.9 |
| QBit, 10 bits | 0.908 | 335.75 | 536.7 |
| QBit, 12 bits | 0.992 | 407.50 | 642.5 |
| QBit, 16 bits | 1.000 | 522.50 | 854.1 |

- QBit at 12 bits reached mean recall of 0.950–0.992 across the eight selectivity and top-k scenarios. It read about 25% fewer bytes than Exact, while Exact had lower median latency in all eight.
- HNSW with `ef_search=128` and fetch multiplier 2.0 reached 0.983 Recall@10 at 17.50 ms p50 without a filter. With the 1.34% filter, explicit postfiltering filled 9.2% of the requested results on average at 17.75 ms p50.
- Exact and ExactPrefilter matched the ground truth in every measured case. The warmed vector index cache occupied 1.72 GiB. Container memory samples were unavailable for the main run.

These observations apply to the measured Movies workload on one ClickHouse version. The 12-query sample provides limited coverage of GLS groups and latency tails.

## Benchmark methods

- **HNSW** uses ClickHouse's vector similarity index with `postfilter` and `auto`. The main run used `M=32`, `ef_construction=128`, BFloat16 index quantization, `ef_search` values of 128 and 256, fetch multipliers of 1.0 and 2.0, and rescoring disabled.
- **QBit** uses `L2DistanceTransposed` to scan eligible vectors with 4, 8, 10, 12, or 16 bit planes. The precision setting changes the planes read by the query. The physical QBit column is shared across precisions.
- **Exact** scans the BFloat16 vector column without a vector index.
- **ExactPrefilter** uses `vector_search_filter_strategy='prefilter'` on the indexed table. It applies the predicate and then computes exact distances over eligible rows.

The benchmark generates rating thresholds from the existing `avgrating` values and samples query vectors from Movies with a fixed seed. Each query's source movie ID is excluded from its own candidates. The ground truth is computed offline over the same BFloat16-rounded values. Per-query global–local selectivity (GLS) is measured at a neighborhood size of 2,048, with 8,192 recorded for sensitivity analysis. The HDF5 files are read-only.

## Reproduce the main run

Use Python 3.12.14 and Docker with Compose v2. The checked-in configuration is a starting point for smoke testing and reproducing the main run.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
cp configs/pilot.yaml configs/main.yaml
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The default image is ClickHouse 26.8.44.3. Compose configures 4 CPUs and a 4 GiB container memory limit, and the ClickHouse profile uses up to four query threads.

Edit the following fields in `configs/main.yaml`, keeping the other values from the checked-in configuration.

| YAML field | Value |
| --- | --- |
| `project.output_dir` | `results/main` |
| `qbit.precision` | `[4, 8, 10, 12, 16]` |

Keep `source.queries.count` and `workload.query_count` at 12 and `execution.repeats` at 2. Run the following from the repository root.

```bash
python benchmark.py download-morevec
python benchmark.py inspect-data --path data/datasets/MoRe_large
docker compose up -d
python benchmark.py --config configs/main.yaml preflight
python benchmark.py --config configs/main.yaml prepare
python benchmark.py --config configs/main.yaml load
```

The inspection report at `data/hdf5_inspection.json` shows the HDF5 files and keys. If your download uses a different path, update `source.data_file` before preparing the workload.

Run a smoke check with the checked-in configuration so its CSVs go to `results/raw/`. Then run and analyze the main experiment in its own output directory.

```bash
python benchmark.py smoke --max-cases 2
python benchmark.py --config configs/main.yaml run
python benchmark.py --config configs/main.yaml analyze
```

Use `run --resume` to continue an interrupted run with the same configuration and output directory. Use a fresh output directory for a new series so the append-only raw measurements remain attributable to their run. If the prepared workload and matching ClickHouse tables already exist, changing only QBit query precision does not require rerunning `prepare` or `load`.

## Outputs

| Path | Contents |
| --- | --- |
| `data/prepared/` | Query and filter workload, ground truth, and dataset/workload signatures |
| `results/main/raw/configurations.csv` | One row per method configuration |
| `results/main/raw/measurements.csv` | Per-query recall, fill rate, server latency, read rows, read bytes, and query memory |
| `results/main/raw/resource_snapshots.csv` | Vector index cache and container memory snapshots, where available |
| `results/main/raw/build_info.json` | Table build times, part counts, and on-disk sizes recorded by `load` |
| `results/main/raw/run_manifest.json` | ClickHouse version and image ID, experiment settings, and workload signatures |
| `artifacts/explain/` | Saved `EXPLAIN indexes = 1` plans |
| `results/main/analysis/` | Aggregates, Pareto frontiers, summary, and PNG/PDF plots |

`analyze` runs offline and leaves the input CSVs intact. Use `--no-plots` to generate the tabular outputs only, or `--only-plots` to regenerate figures. Slice-specific plots use `analysis.focus_k`, `analysis.focus_sigma`, and `analysis.focus_gls_group`. Pareto frontiers compare configurations within matching filter, selectivity, GLS, and top-k scenarios.

The runner clears the vector index cache before warming each configuration. `read_bytes` measures data accounted for by ClickHouse. Query memory, index cache occupancy, and container memory are separate metrics.

## References

- [MoReVec benchmark and data](https://github.com/aabylay/ANN-benchmark-HQ)
- [ClickHouse vector search and QBit documentation](https://clickhouse.com/docs/guides/use-cases/ai-ml/vector-search)

## License

The benchmark code is [MIT-licensed](LICENSE). MoReVec and ClickHouse are distributed under their own terms.

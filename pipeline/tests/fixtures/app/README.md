# Synthetic fixtures for the coding app tests

Everything here is invented for tests. The decision texts are NOT real court
decisions and the case names are fictitious. `tests/test_coding_app.py` copies this
folder into a temporary data root, builds `data/interim/frame.parquet` from
`frame.json` and the passage files from the texts, and plants "sentinel" files for
the other coder and `llm_runs/` to prove the app never reads them.

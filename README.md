# PPV Strain Predictor

Streamlit app for plum pox virus (PPV) strain assignment (D, M, T, C, W)
from a nucleotide sequence. Canonical 6-mer centroid model trained on 581
high-confidence ORF sequences (D 336, M 139, T 58, C 28, W 20).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Deploy on Streamlit Community Cloud with main file `app.py`.

## What it does
- Strain assignment with centroid cosine and margin
- 12-window ancestry pattern and mosaic-candidate flag (not a formal
  recombination test)
- Nearest reference sequences (k-mer cosine and best-offset identity)
- CP 140 nt primer check (*in silico* only)
- Auxiliary host and country archive-similarity scores. These are **not**
  host or origin determination; see validation limits in the report.

## Validation
Strain balanced accuracy was 1.0000 in random, cluster, country, host,
batch-proxy and period splits (centroid). Host and country prediction were
weak under group-external splits. Full table: `validation_results.tsv`.

## Files
`app.py`, `predictor.py`, `model.json`, `references.fasta.gz`,
`references.tsv`, `reference_vectors.json.gz`, `examples/`, `tests/`.

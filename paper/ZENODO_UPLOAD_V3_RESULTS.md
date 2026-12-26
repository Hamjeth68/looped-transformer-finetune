# Zenodo upload: Loop or Drop? v3 fairness results

Create a **new Zenodo record**, not a new version of the v1 paper. The v3 fairness study has its
own preregistration and reports a result that qualifies the earlier v1 finding; combining it into the
older record would obscure the chronology and replace neither result.

## Release gate

Do not start the Zenodo upload until all of these are verified:

1. `ledger/v3_run_inventory.json` reports `"status": "complete"`.
2. `src/paired.py --study v3` has been regenerated to a temporary location and matches the retained
   ledger.
3. `src/v3_release.py` has regenerated `paper/v3_numbers.tex`, `paper/v3_results_table.tex`, and
   `paper/v3_zenodo_metadata.json`.
4. The v3 PDF has compiled and has been visually reviewed.
5. The release source, all permitted evidence, and the preserved interrupted attempt are included or
   referenced in the archive.
6. The release notes disclose that run directories do not record their source commit.

## Metadata and files

Use the generated `paper/v3_zenodo_metadata.json` as the metadata source of truth. Attach:

- `v3_results.pdf`;
- the report source and generated inputs;
- v3 preregistration PDF;
- v3 run inventory and paired-analysis ledger;
- frozen v3 configs and permitted run artifacts;
- a source archive linked to an immutable Git release.

After publication, verify the public record, its version, creators, license, metadata, files,
related identifiers, and DOI. Record that verification additively; never replace the v1 Zenodo
record or describe the v3 report as peer reviewed.

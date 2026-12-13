# Public study inputs

The collection is sufficient to build and explore the app offline. The compressed files contain already public measurements and detailed studies. The training guides explain which experiments also need private data or trained weights.

| File | Contents | Producer |
| --- | --- | --- |
| `collection.json` | Model identifiers, file lists, archive hashes and the public source revision | [Collection loader](../../src/olmicro_explorer/explorer/collection.py) |
| `measurements.zip` | JSON for the baseline policies, token traces, experiment panels and evaluations | Reviewed model exports |
| `supplements.zip` | Individual interactive studies and their supporting CSV and JSON downloads | Reviewed study attachments |
| `replications.json` | Matched policy comparisons | [Replication protocol](../../docs/REPLICATIONS.md) |
| `method_lab.json.gz` | Probes, interventions, model edits and controls | [Methods lab](../../docs/METHOD_LAB.md) |
| `answer_lab.json.gz` | Reward interventions, generated answers, feature and circuit measurements | [Answer lab](../../docs/ANSWER_LAB.md) |

The loader checks the digests, model order, exact file lists and allowed paths. It regenerates the app from source. The archives exclude the old application shell, derived findings and duplicate JavaScript data wrappers.

## Change the inputs

For new measurements, run the relevant study producer in a separate workspace and check its output before replacing the corresponding results file. Update the schema validator and regression cases when changing a study design. Each study's portable report can be tested independently.

To recreate the two input ZIPs from the original reviewed export, check out the revision in `collection.json` into a separate directory and run the following from the repository root. This import is only for maintainers replacing the underlying baseline.

```sh
PYTHONPATH=src python -c 'from pathlib import Path; from olmicro_explorer.explorer.collection import package; package(Path("../reviewed-export"), Path("build/inputs"))'
```

Compare the resulting inputs and manifest together. Changing a baseline requires checking the source hashes in `explorer/provenance.py`, the findings and the report audit. Keep raw private inputs outside these archives.

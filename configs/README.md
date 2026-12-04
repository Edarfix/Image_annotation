# Configurations

YAML files read by the RF100-VL code (`src/ovannot/rf100vl/`) and the leaderboard and report
builders.

| Folder | One file per | Holds | From |
|---|---|---|---|
| `models/` | model | `kind` (wrapper), exact checkpoint and revision, licence and where it was checked, endpoint or device, precision, coordinate format and its source | M2 |
| `datasets/` | dataset group | the RF100-VL datasets of a group (`rf100vl_dev`, `rf100vl_all`) | M1 |
| `pipelines/` | pipeline | sources, fusion variants (frozen weights), recipes (model commands + the results each step must reproduce), README | |
| `rf100vl/` | input of the RF100-VL pipelines | evaluation lists, LLM-expanded names, prompts, agent and builder settings | |

No secret goes in these files: tokens and keys come from the environment (`HF_TOKEN`,
`ROBOFLOW_API_KEY`).

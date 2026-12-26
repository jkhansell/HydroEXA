# Circular dam break — scaling study

JUBE workflows for the strong-scaling study of the circular dam break.
The CI check lives in `../ci/` and is HydroEXA-only. Each workflow directory is
self-contained: it owns its runner/generator copies, input templates, generated
`inputs/` cache and `outputs/` directory.

```
scaling/
├── hydroexa/     # HydroEXA sweep: {cpu, gpu, gpu-node} x {single_level, amr}
└── serghei/      # reference run (1 GPU by default)
```

Both workflows operate on their own local case directories:

| workflow | data directory | outputs |
|---|---|---|
| `hydroexa/` | `hydroexa/` | `hydroexa/outputs/` |
| `serghei/` | `serghei/` | `serghei/outputs/` |

```bash
cd hydroexa && ./juberun.sh kabre-v100 && ./juberesults.sh
cd ../serghei && ./juberun.sh kabre-v100 && ./juberesults.sh
```

Machine selection is a JUBE tag (`kabre-v100`, `kabre-l40s`, `frontier`,
`aurora`, `local`); see each workflow's README for the parameter space and
result columns.

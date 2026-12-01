## Running the project

Run all commands from the repository root.

### 1. Install dependencies

```bash
python -m pip install -r requirements_rq1.txt
python -m pip install matplotlib
```

### 2. Generate the simulation data

```bash
python generate_data.py --seed 527 --replicates 1000 --output simulation_data_main
```

This generates 1,000 replicates for each predictor correlation
(rho = 0 and 0.5), saved in separate subfolders.
Each replicate contains 54 response vectors.

If this dataset has already been generated, proceed to Step 3.
The generator does not overwrite existing files.

### 3. RQ1: Calculate FDR and power

```bash
python analyze_rq1.py --data simulation_data_main --output results_rq1 --limit 1000 --k 70 --q 0.1
python plot_rq1.py --results results_rq1 --output figures_rq1
```

The summary is saved to `results_rq1/rq1_summary.csv`.
Keep the replicate-level results: RQ2 and RQ3 require them.

### 4. RQ2: Compare losses at each stage

```bash
python analyze_rq2.py --results results_rq1 --output results_rq2
python plot_rq2.py --results results_rq2 --output figures_rq2
```

RQ2 reuses RQ1 results without refitting the models.
It compares screening loss, knockoff-stage loss, and changes
in screened-set membership across error settings.

### 5. RQ3: Evaluate variance rescaling

```bash
python analyze_rq3.py --data simulation_data_main --rq1 results_rq1 --output results_rq3 --limit 1000
python plot_rq3.py --results results_rq3 --output figures_rq3
```

RQ3 compares unadjusted, estimated, and oracle rescaling under
Gaussian heteroskedastic errors. The three methods use the same
screened variables within each replicate.

### Output folders

- `simulation_data_main/`: generated simulation data.
- `results_rq1/`, `results_rq2/`, `results_rq3/`: analysis results.
- `figures_rq1/`, `figures_rq2/`, `figures_rq3/`: figures.

Generated data and replicate-level results are excluded from GitHub.
Regenerate them using the commands above, or obtain them from a
group member. Summary files and figures are included in the repository.

For reproducibility, use the same code version, seed, parameter
settings, and dependency versions.

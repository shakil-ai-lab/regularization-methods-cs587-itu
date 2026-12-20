# CS587: Regularization under Multicollinearity

Run from this folder, in order:

    pip install -r requirements.txt
    python src/data_generator.py     # 75 datasets + pilot
    python src/verify_data.py        # checks, correlations, ground truth
    python src/run_experiments.py    # five models (resumable)
    python src/analyze_results.py    # tables, tests, figures

- `results/metrics/`: current results (wider tuning grids)
- `results/original_run/`: CSVs from the original notebook (narrower grids)
- `results/figures/`: plots for the report
- `notebooks/01_dataset_generation.ipynb`: original exploratory notebook

To rerun experiments from scratch, delete `results/metrics/parts/`.

## Interactive app

    streamlit run app/app.py

Opens in the browser at http://localhost:8501. Five tabs:

1. **The Problem**: correlation heatmap, condition number, VIF; animation of ρ rising 0 → 0.95
2. **Live Lab**: fit all five models on one simulated dataset (sidebar controls, manual or CV/1-SE α);
   animation of the experiment repeated on 50–200 datasets
3. **How Each Technique Works**: animations of the regularization path, the optimizer
   (L1 diamond vs L2 circle) and the bias–variance trade-off
4. **Evidence**: interactive view of the saved 75-dataset results and paired tests
5. **Real Data**: built-in diabetes example or your own CSV: collinearity diagnosis, CV prediction,
   bootstrap stability, and semi-synthetic mode (real features, known true coefficients)

Every animation has Play/Pause and a frame slider. "Prepare GIF + HTML downloads" exports a GIF
for slides and a standalone HTML file that plays offline.

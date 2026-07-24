# DALI: Diffusion-based Active Learning for Inverse Design

DALI is an active-learning framework that learns **a conditional generator from performance targets (\(y\)) to operating or composition conditions (\(x\))** for chemical process and materials design. Instead of fitting the forward model \(y = f(x)\), DALI directly approximates the distribution \(p(x\,|\,y)\) so you can sample candidate conditions expected to achieve desired performance. Tensor names in the codebase follow legacy conventions, but all comments and documentation use the manuscript’s notation **\(y\)=performance input, \(x\)=condition output**.

## Inverse-design workflow
1. **Performance filtering**: Specify the desired performance range. The script samples candidate performance targets from the learned \(y\) distribution and keeps the top set using weighted sums or Pareto criteria.
2. **Conditional diffusion generation**: For every selected performance target, the CondDiffu model generates multiple condition samples \(x\). Throughout the pipeline, \(y\) denotes the input performance and \(x\) denotes the output conditions.
3. **Condition-space selection**: The generated batch is scored by combining uncertainty (k-NN distance) and diversity (greedy max-min). Only the selected conditions are evaluated by the XGBoost surrogate (oracle) and appended to the dataset for retraining.

## Key features
- **Single vs. multi-objective optimization**: Toggle between weighted-sum or Pareto filtering to reflect different objective formulations.
- **Serial vs. batch exploration**: Adjust batch size to propose one or many candidates per iteration according to experimental constraints.
- **Modular components**: Swap or extend the performance filter, condition sampler, and uncertainty/diversity criteria to adapt the framework to new black-box optimization problems.

## Repository structure
- `exec_active_learning.py`: Weighted-sum single-objective active-learning loop.
- `exec_active_learning_pareto.py`: Multi-objective variant with Pareto filtering.
- `ml/`: FCNN, CondDiffu, and related performance-to-condition models.
- `util/`: Data loaders and evaluation utilities.
- `dataset/`: Example Excel dataset.

## Installation
1. Clone the repository in a Python 3.10+ environment.
   ```bash
   git clone https://github.com/<your-org>/DALI.git
   cd DALI/DALI
   ```
2. (Recommended) Create and activate a virtual environment.
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install required packages.
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Usage
- Example data lives in `dataset/methane_conv.xlsx`. Within the scripts, `IDX_INPUT_VARS` (performance \(y\)) and `IDX_OUTPUT_VARS` (conditions \(x\)) define the column indices.
- Run the single-objective active-learning loop:
  ```bash
  python exec_active_learning.py \
    --initial-train-size 200 \
    --trials 20 \
    --batch-size 5 \
    --num-target-candidates 200 \
    --num-comp-samples 8
  ```
- Run the multi-objective variant with Pareto filtering:
  ```bash
  python exec_active_learning_pareto.py \
    --initial-train-size 200 \
    --trials 20 \
    --batch-size 5 \
    --num-target-candidates 200 \
    --num-comp-samples 8 \
    --mode pareto
  ```
- Logs and checkpoints are written to `save_active/`. When a GPU is available it will be used automatically; regardless of legacy tensor names, **\(y\) is the performance input and \(x\) is the condition output**.

## Citation
If you build on this framework, please cite the forthcoming DALI manuscript. Replace the placeholder below with the final publication details when available.
```bibtex
@article{dali_inverse_design,
  title   = {DALI: Diffusion-based Active Learning for Inverse Design regarding Flexible Optimization of Chemical Processes},
  author  = {Gwang-Noh Ahn*, Amirreza Mottafegh, Gyoung S. Na},
  journal = {-},
  year    = {-},
  note    = {Preprint in preparation}
}
```

## License
The license will be finalized upon publication. Until then, please contact the repository owner before reuse or distribution.

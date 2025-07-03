# Perturbation Disentanglement for Cellular Data

Code for disentangling perturbations towards controllable generation. A CZI AI Residency project, led by Berker Demirel in the Locatello Group at IST Austria in collaboration with scientists at CZI.

## Getting Started

### Prerequisites

-   [uv](https://github.com/astral-sh/uv)

### Installation

1.  **Create a virtual environment:**

    ```bash
    uv venv
    ```

2.  **Activate the virtual environment:**

    ```bash
    source .venv/bin/activate
    ```

3.  **Install dependencies:**

    ```bash
    uv pip install -e .
    ```

## Usage

### Training

To train the model, run the `train.py` script using `accelerate`. You can specify the number of processes with the `--num-processes` flag. The training configuration can be modified in the files under `sc_perturb/cfgs/` or overridden via the command line.

```bash
# Example training command with 8 processes
accelerate launch --num-processes=8 sc_perturb/train.py
```

For Out-of-Distribution (OOD) training, you can use the `train_ood.py` script:

```bash
# Example OOD training command with 8 processes
accelerate launch --num-processes=8 sc_perturb/train_ood.py
```

### Evaluation

The evaluation scripts are located in the `sc_perturb/evaluation/` directory. These scripts can be run to generate qualitative and quantitative results.

For example, to perform qualitative analysis and generate PCA plots, you can run the `qualitative_analysis_ophenom_with_manual_generation.py` script. You will need to set the `MANUAL_GENERATION` flag to `True` and provide the path to your trained model checkpoint.

```bash
# Example evaluation command
python sc_perturb/evaluation/qualitative/qualitative_analysis_ophenom_with_manual_generation.py
```

Make sure to modify the script to point to your model checkpoint and set other parameters as needed.

## Code of Conduct

This project adheres to the Contributor Covenant [code of conduct](https://github.com/chanzuckerberg/.github/blob/master/CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code. Please report unacceptable behavior to [opensource@chanzuckerberg.com](mailto:opensource@chanzuckerberg.com).

## Reporting Security Issues

If you believe you have found a security issue, please responsibly disclose by contacting us at [security@chanzuckerberg.com](mailto:security@chanzuckerberg.com).

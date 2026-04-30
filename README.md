# XOR Neural Network with PyTorch

This project trains a small feed-forward neural network to learn the XOR classification problem using PyTorch. It includes dataset generation, model definition, training, evaluation, simple visualization utilities, and TensorBoard logging.

## Project Overview

The core workflow is:

1. Generate a noisy XOR dataset in `dataset.py`
2. Define a two-layer neural network in `model.py`
3. Train the model in `train.py`
4. Evaluate saved weights in `eval.py`
5. Visualize samples and decision boundaries with `utils.py`
6. Log training metrics with TensorBoard in `metrics.py`

## Files

- `dataset.py` creates a synthetic XOR dataset with optional Gaussian noise.
- `model.py` defines the `NeuralNetwork` class, device selection, and seed setup.
- `train.py` trains the model and saves weights to `model.tar`.
- `eval.py` loads `model.tar` and reports classification accuracy.
- `utils.py` plots the dataset and the learned decision boundary.
- `metrics.py` logs loss curves and model graphs to TensorBoard.
- `wandb_2.py` contains a separate Weights & Biases experiment for CIFAR-100.
- `requirement.txt` lists the package versions currently noted in the project.

## Requirements

This project is written for Python and uses PyTorch-based tooling. The repository currently includes a `requirement.txt` file with the package list:

```txt
python == 3.13
torchvision == 2.12
numpy == 2.14
matplotlib == 2.16
tqdm == 2.15
```

You will also need `torch`, and `metrics.py` requires TensorBoard support from `torch.utils.tensorboard`.

## Setup

Create and activate a virtual environment, then install the dependencies you use in your environment.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision numpy matplotlib tqdm seaborn tensorboard
```

## How to Run

Train the XOR model:

```powershell
python train.py
```

Evaluate the saved checkpoint:

```powershell
python eval.py
```

Visualize the dataset or decision boundary:

```powershell
python utils.py
```

Run TensorBoard logging:

```powershell
python metrics.py
tensorboard --logdir .log
```

## Output

- Trained weights are saved to `model.tar`.
- TensorBoard logs are written to `.log/experiment_1` by default.
- Extra experiment artifacts may appear in `wandb/`, `metrics/`, or `data_path/` depending on what scripts you run.

## Notes

- The model uses a binary classification setup with `BCEWithLogitsLoss`.
- The dataset is synthetic, so there is no external download required for the XOR workflow.
- `wandb_2.py` is a separate CIFAR-100 experiment and is not part of the main XOR training pipeline.
- The dependency file is named `requirement.txt`; if you want standard Python tooling support, you may later want to rename it to `requirements.txt`.

# MechDDI

Official implementation for **MechDDI: Case-Based Pharmacological Reasoning for Drug-Drug Interaction Prediction with LLMs**.

MechDDI combines graph-based DDI prediction, path-based pharmacological evidence, case retrieval, and large language models to predict and explain drug-drug interactions.

## Environment

The GNN and data-processing components are built on the EmerGNN setting. Please configure the basic Python, PyTorch, CUDA, and dependency environment by following the official [EmerGNN repository](https://github.com/LARS-research/EmerGNN).

After the EmerGNN environment is ready, install any additional packages required by the LLM and retrieval stages used in this repository, such as `transformers`, `sentence-transformers`, `openai`, `vllm`, and `volcenginesdkarkruntime` if you run the corresponding backends.

## Data

We use the DrugBank and TWOSIDES datasets provided by [EmerGNN](https://github.com/LARS-research/EmerGNN). Please follow the EmerGNN data preparation instructions and place the processed dataset files under the corresponding `DrugBank/data/` and `TWOSIDES/data/` directories.

## Repository Structure

- `DrugBank/`: MechDDI pipeline on the DrugBank benchmark.
- `TWOSIDES/`: MechDDI pipeline on the TWOSIDES benchmark.

Each dataset folder contains scripts for preparing descriptions and embeddings, running the GNN model, building the case repository, retrieving similar cases, and calling LLMs for final reasoning.

## Quick Start

The following example uses the DrugBank pipeline. Run commands from the `DrugBank` folder:

```powershell
cd DrugBank
```

### 1. Generate Drug Descriptions and Embeddings

```powershell
python description.py
python embedding.py
```

`description.py` generates brief textual descriptions for drugs, and `embedding.py` encodes them for downstream retrieval.

### 2. Run the GNN Model

First train/evaluate the GNN model:

```powershell
python evaluate.py
```

Then export the artifacts used by MechDDI, including test paths, candidate predictions, and training paths:

```powershell
python evaluate.py --vis 1 --record 1 --sub 1
```

### 3. Build the Case Repository

By default, this uses all cases from the training-path file produced in Step 2.

```powershell
python build.py
```

### 4. Optional Cluster Sampling

Use k-medoids sampling to construct a compact case repository:

```powershell
python kmedoids.py
```

### 5. Hybrid Case Retrieval

Retrieve relevant cases for each test instance. Tune the retrieval hyperparameters as needed. For example, `filter=1` uses the sampled cases.

```powershell
python retrieve.py
```

### 6. LLM Inference

Run with a local Llama model. Replace the model path/name in the script with your local checkpoint when needed.

```powershell
python chat.py --lama 1
```

Run with DeepSeek. Configure the API key and model settings in `chat.py` before running.

```powershell
python chat.py --lama 4
```

## Notes

- Model paths, CUDA device IDs, and API keys are intentionally left as local configuration items. Please update them according to your machine and inference backend.
- The TWOSIDES workflow follows the same overall stages as DrugBank, with dataset-specific file names and scripts under `TWOSIDES/`.

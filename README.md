# Improving Domain-specific NER with Synthetic Data

This repository provides code and datasets for the master's thesis **Improving Domain-specific NER with Synthetic Data**.

The thesis investigates whether **synthetic training data** generated using `Qwen/Qwen3-4B-Instruct-2507` can improve **named entity recognition (NER)** in scientific publications related to renewable energy, biodiversity, and environmental sustainability.

Using GLiNER with the pretrained `numind/NuNerZero_span` checkpoint, three fine-tuning approaches are compared: **silver-annotated data**, **synthetic data**, and **combined training data**. The experiments cover 16 domain-specific entity categories and investigate different few-shot prompting strategies, dataset sizes, and annotation guidelines.

This work builds on the [Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage), which provides the underlying NLP framework and supporting components used in the experiments.

This repository contains scripts developed or modified specifically for the master's thesis rather than the complete Sustainability ENGAGE framework. The original project is required to reproduce the experiments.

---

## Repository Structure

```text
.
├── Evaluation/
│   └── evaluate.py
├── data/
│   ├── raw/
│   ├── silver/
│   └── gold/
├── data_conversion/
│   ├── create_gliner_training_data.py
│   └── create_gliner_training_data_with_syn.py
├── finetuning/
│   ├── finetune_nunerzero_span.py
│   └── finetune_nunerzero_span_synth.py
├── synthetic_data/
│   ├── with_guidelines/
│   └── without_guidelines/
│       ├── few_shot_experiment/
│       └── example_size_experiment/
├── synthetic_data_generation/
│   ├── synthetic_data-base_prompt.py
│   └── synthetic_data-guidelines_improved.py
├── requirements.txt
└── README.md
```

### Key Components

#### `Evaluation/`

Contains scripts for evaluating baseline and fine-tuned NER models.

- `evaluate.py` — Evaluates models using precision, recall, and F1 score within the Sustainability ENGAGE evaluation pipeline.

#### `data/`

Contains raw data, silver-annotated training data, and gold-standard evaluation data.

- `raw/` — Raw data used to prepare the silver-annotated dataset, along with a script for DOI-based deduplication.
- `silver/` — Silver-annotated scientific texts stored as a compressed `.tar.gz` archive.
- `gold/` — Manually annotated gold-standard data stored in Hugging Face Datasets format.

The silver-annotated dataset is used for training, while the gold-standard dataset is used exclusively for evaluation. DOI-based deduplication was performed to prevent publication-level overlap between the datasets.

#### `data_conversion/`

Contains scripts for validating and converting datasets into the GLiNER-compatible training format.

- `create_gliner_training_data.py` — Converts silver-annotated data into GLiNER-compatible training examples.
- `create_gliner_training_data_with_syn.py` — Converts synthetic data into GLiNER-compatible training examples.

#### `finetuning/`

Contains scripts for fine-tuning the pretrained NuNER Zero-span checkpoint.

- `finetune_nunerzero_span.py` — Fine-tunes GLiNER using silver-annotated data.
- `finetune_nunerzero_span_synth.py` — Fine-tunes GLiNER using synthetic or combined training data.

#### `synthetic_data/`

Contains synthetic NER datasets generated using Qwen.

- `with_guidelines/` — Datasets generated with annotation guidelines using 6, 8, and 10 few-shot examples.
- `without_guidelines/few_shot_experiment/` — Datasets generated without annotation guidelines using 6, 8, and 10 few-shot examples, targeting 250 entity mentions per entity category.
- `without_guidelines/example_size_experiment/` — Datasets generated using eight-shot prompting with 200, 400, 600, or 800 targeted entity mentions per entity category.

#### `synthetic_data_generation/`

Contains scripts for generating synthetic NER training data.

- `synthetic_data-base_prompt.py` — Generates synthetic NER examples using baseline prompting without additional annotation guidelines.
- `synthetic_data-guidelines_improved.py` — Generates synthetic examples with additional annotation guidelines.

#### `requirements.txt`

Contains the additional Python dependencies required for synthetic data generation, fine-tuning, and evaluation.

---

## How to Use

### 1. Clone the Repository

Clone this thesis repository:

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
```

The experiments build on the [Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage).

Clone or obtain the original project:

```bash
git clone https://gitlab.uzh.ch/LiRI/projects/engage.git
```

Access to the original project may require appropriate permissions.

The original Sustainability ENGAGE framework provides the supporting modules, configuration files, and utilities required by the scripts in this thesis repository.

### 2. Set Up the Environment

#### Create a Conda Environment

Create and activate a dedicated Python environment:

```bash
conda create -n engage-ner python=3.11 -y
conda activate engage-ner
```

#### Install the Sustainability ENGAGE Framework

Navigate to the root directory of the original Sustainability ENGAGE project:

```bash
cd /path/to/engage
```

Install the framework using its provided setup instructions:

```bash
pip install -e .
```

The `pip install -e .` command must be executed from the root directory of the original Sustainability ENGAGE project.

#### Install Additional Dependencies

Navigate to the root directory of this thesis repository:

```bash
cd /path/to/thesis-repository
```

Install the additional dependencies:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file contains the following packages:

```text
gliner
protobuf
zshot
openai
datasets
evaluate
json2xml
```

These packages provide additional functionality for model fine-tuning, synthetic data generation, dataset loading, and evaluation.

#### Install PyTorch with CUDA Support

Depending on the computing environment, the installed PyTorch version may not be compatible with the available GPU or NVIDIA driver.

If GPU compatibility issues occur, it is recommended to reinstall PyTorch with the appropriate CUDA support.

For a CUDA 12.6-compatible PyTorch installation, uninstall the existing PyTorch packages:

```bash
pip uninstall -y torch torchvision torchaudio
```

Then install the CUDA-compatible versions:

```bash
pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu126
```

The appropriate PyTorch and CUDA versions depend on the available hardware and NVIDIA driver. For other configurations, consult the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

PyTorch is installed separately from `requirements.txt` because the required version depends on the computing environment.

#### Verify the Environment

Check for dependency conflicts:

```bash
pip check
```

Verify the PyTorch installation and GPU availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The CUDA availability check should return `True` if GPU support is configured correctly.

Verify that the additional dependencies can be imported:

```bash
python -c "import gliner, google.protobuf, zshot, openai, datasets, evaluate, json2xml; print('All imports successful')"
```

Additional dependencies or compatible package versions may be required depending on the Sustainability ENGAGE framework version and the local computing environment.

Ensure that the Conda environment is activated before running the scripts:

```bash
conda activate engage-ner
```

### 3. Prepare the Datasets

Before running the experiments:

1. Extract the compressed silver-annotated dataset provided in `data/silver/`.
2. Ensure that the gold-standard dataset in `data/gold/` contains its Arrow data file and Hugging Face metadata files.
3. If starting from the raw data, use the provided DOI-based deduplication script to remove publications overlapping with the gold-standard dataset.
4. Place the datasets in the corresponding directories of the Sustainability ENGAGE project or adjust the input and output paths in the scripts.

The original experiments were conducted within the Sustainability ENGAGE framework, with datasets stored under:

```text
data/local/ner/
```

Some scripts rely on the original project's directory structure. When executing the scripts independently, their default paths or project-root resolution may need to be adjusted.

Absolute paths are recommended when working across the two repositories.

### 4. Start the Qwen Inference Server

Synthetic data generation uses `Qwen/Qwen3-4B-Instruct-2507` through vLLM.

Start the inference server using Apptainer:

```bash
CUDA_VISIBLE_DEVICES=0 apptainer run --nv \
  docker://vllm/vllm-openai:v0.24.0-x86_64-cu129-ubuntu2404 \
  Qwen/Qwen3-4B-Instruct-2507 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype float16 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 1024 \
  --enforce-eager
```

The inference server provides an OpenAI-compatible API at:

```text
http://localhost:8000/v1
```

Keep the server running in a separate terminal while generating synthetic data.

Adjust the GPU device, GPU memory utilization, and maximum model context length according to the available hardware.

The maximum model context length may need to be increased when using longer annotation guidelines or a larger number of few-shot examples.

**Note:** This step is only required when generating new synthetic data. It can be skipped when using the synthetic datasets already provided in this repository.

### 5. Generate Synthetic Data

Two synthetic data generation scripts are provided: one using baseline prompting and one using additional annotation guidelines.

Navigate to the root directory of this thesis repository:

```bash
cd /path/to/thesis-repository
```

Ensure that the Qwen inference server is running and that the reference dataset and output paths configured in the scripts point to the correct locations.

#### Without Annotation Guidelines

```bash
python synthetic_data_generation/synthetic_data-base_prompt.py \
  --synthetic_entities_per_label 250 \
  --temperature 0.8 \
  --few_shot_sentence_count 8 \
  --max_entity_occurrences 5 \
  --output_file synthesized_data_8shot_250_initial_prompt.json
```

#### With Annotation Guidelines

```bash
python synthetic_data_generation/synthetic_data-guidelines_improved.py \
  --synthetic_entities_per_label 250 \
  --temperature 0.8 \
  --few_shot_sentence_count 8 \
  --max_entity_occurrences 5 \
  --output_file synthesized_data_8shot_250_guidelines.json
```

#### Generation Parameters

| Parameter | Description |
|---|---|
| `--synthetic_entities_per_label` | Target number of synthetic entity mentions per entity category. |
| `--temperature` | Sampling temperature used during generation. |
| `--few_shot_sentence_count` | Number of few-shot examples included in the prompt. |
| `--max_entity_occurrences` | Maximum number of occurrences of an individual entity expression. |
| `--output_file` | Name of the generated output file. |

Adjust these parameters to reproduce the different few-shot prompting and dataset size experiments.

The synthetic data generation experiments include:

- Few-shot prompting with 6, 8, and 10 examples.
- Prompting with and without additional annotation guidelines.
- Eight-shot prompting with different target numbers of entity mentions per category.

The generated datasets must be converted into the GLiNER-compatible training format before fine-tuning.

### 6. Convert the Training Data

The silver-annotated and synthetic datasets must be converted into the token-based training representation required by GLiNER.

The following commands use configurable input and output paths.

#### Silver-Annotated Data

```bash
python data_conversion/create_gliner_training_data.py \
  --input-dir /path/to/engage/data/local/ner/outputs/engage-ft-auto-filtered \
  --output-file /path/to/engage/data/local/ner/gliner_training_data_filtered/data.json
```

This script validates and converts the silver-annotated dataset into GLiNER-compatible training examples.

#### Synthetic Data

```bash
python data_conversion/create_gliner_training_data_with_syn.py \
  --input-file /path/to/engage/data/local/ner/synthesized_data_8shot_250_initial_prompt.json \
  --output-file /path/to/engage/data/local/ner/synthesized_data_filtered_8shot_250_initial_prompt.json
```

This script validates and converts the generated synthetic dataset into GLiNER-compatible training examples.

#### Conversion Parameters

| Parameter | Description |
|---|---|
| `--input-dir` | Directory containing the silver-annotated input files. |
| `--input-file` | Input file containing the generated synthetic dataset. |
| `--output-file` | Path to the converted GLiNER-compatible dataset. |

Replace the example paths with the actual locations of the datasets.

If a script relies on the original Sustainability ENGAGE directory structure to determine its default paths, place it in the appropriate project directory or adjust its project-root resolution accordingly.

### 7. Fine-Tune the Model

The fine-tuning scripts use the pretrained `numind/NuNerZero_span` checkpoint.

Three fine-tuning approaches are supported:

- Silver-annotated training data.
- Synthetic training data.
- Combined silver-annotated and synthetic training data.

Ensure that the datasets have been converted into the GLiNER-compatible format before starting fine-tuning.

The following commands use script paths relative to the root directory of this thesis repository.

#### Silver-Annotated Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=1 \
python finetuning/finetune_nunerzero_span.py \
  --train_files /path/to/engage/data/local/ner/gliner_training_data_filtered/data.json \
  --model_name numind/NuNerZero_span \
  -o /path/to/engage/data/local/ner/models/silver_20 \
  -f \
  --batch_size 3 \
  --accumulation_steps 2 \
  --num_train_epochs 2 \
  --train_fraction 0.2
```

The `--train_fraction` parameter determines the proportion of the silver-annotated dataset used for fine-tuning.

The silver-annotated experiments use the following dataset fractions:

```text
0.2, 0.4, 0.6, 0.8, 1.0
```

#### Synthetic-Only Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=1 \
python finetuning/finetune_nunerzero_span_synth.py \
  --train_files /path/to/engage/data/local/ner/synthesized_data_filtered_8shot_250_initial_prompt.json \
  --model_name numind/NuNerZero_span \
  -o /path/to/engage/data/local/ner/models/synthetic_only \
  -f \
  --batch_size 3 \
  --accumulation_steps 2 \
  --num_train_epochs 2 \
  --train_fraction 1.0
```

For synthetic-only fine-tuning, the converted synthetic dataset is supplied directly through the `--train_files` argument.

#### Combined Silver and Synthetic Fine-Tuning

```bash
CUDA_VISIBLE_DEVICES=1 \
python finetuning/finetune_nunerzero_span_synth.py \
  --train_files /path/to/engage/data/local/ner/gliner_training_data_filtered/data.json \
  --synthetic_files /path/to/engage/data/local/ner/synthesized_data_filtered_ext.json \
  --model_name numind/NuNerZero_span \
  -o /path/to/engage/data/local/ner/models/with_syn_20 \
  -f \
  --batch_size 3 \
  --accumulation_steps 2 \
  --num_train_epochs 2 \
  --train_fraction 0.2
```

For combined fine-tuning, the silver-annotated dataset is supplied through `--train_files`, while the additional synthetic dataset is supplied through `--synthetic_files`.

The main combined experiment uses **20% silver-annotated data and a synthetic dataset targeting 200 entity mentions per entity category**, generated with the eight-shot baseline prompt.

Ensure that the synthetic dataset supplied through `--synthetic_files` corresponds to this configuration when reproducing the main combined experiment.

#### Fine-Tuning Parameters

| Parameter | Description |
|---|---|
| `--train_files` | Path to the primary training dataset. |
| `--synthetic_files` | Path to the additional synthetic dataset for combined fine-tuning. |
| `--model_name` | Pretrained model checkpoint. |
| `-o` | Output directory for the fine-tuned model. |
| `--batch_size` | Training batch size. |
| `--accumulation_steps` | Number of gradient accumulation steps. |
| `--num_train_epochs` | Number of training epochs. |
| `--train_fraction` | Fraction of the primary training dataset used for fine-tuning. |

Adjust the dataset paths, output directories, GPU settings, and training parameters according to the experiment configuration and available hardware.

Use separate output directories for different experiments to avoid overwriting existing model checkpoints.

### 8. Evaluate the Model

Evaluation uses the manually annotated gold-standard dataset and the Sustainability ENGAGE evaluation pipeline.

The evaluation requires the additional packages `evaluate`, `json2xml`, and `zshot`, which are included in `requirements.txt`.

If these packages have not already been installed, use:

```bash
pip install evaluate json2xml zshot
```

Navigate to the root directory of the original Sustainability ENGAGE project:

```bash
cd /path/to/engage
```

Ensure that the evaluation configuration points to the correct gold-standard dataset and that the modified evaluation script provided in this repository is integrated into the original framework where necessary.

#### Baseline Evaluation

To evaluate the pretrained baseline model:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 \
python -m engage_nlp.components.ner.evaluate \
  --config src/engage_nlp/components/ner/configs/evaluation_gliner.yaml \
  --model baseline
```

#### Fine-Tuned Model Evaluation

To evaluate a fine-tuned model:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 \
python -m engage_nlp.components.ner.evaluate \
  --config src/engage_nlp/components/ner/configs/evaluation_gliner.yaml \
  --model /path/to/finetuned_model
```

Replace `/path/to/finetuned_model` with the actual location of the fine-tuned model checkpoint.

The evaluation pipeline calculates precision, recall, and F1 score.

The thesis reports mean overall evaluation metrics across five runs.

---

## Sample Data Format

GLiNER training examples contain tokenized text and entity annotations:

```json
{
  "tokenized_text": ["Wind", "turbines", "generate", "electricity", "."],
  "ner": [[0, 1, "wind_energy"]]
}
```

Each training record contains the following fields:

| Field | Description |
|---|---|
| `tokenized_text` | List of tokens representing the input text sequence, including punctuation. |
| `ner` | List of annotated entities. |

Each entity annotation specifies the starting token index, inclusive ending token index, and entity label:

```text
[start_token, end_token, label]
```

The token indices are zero-based, and the ending token index is inclusive.

---

## Experimental Workflow

The general workflow for reproducing the experiments is:

```text
Silver-annotated data          Synthetic data generation
         │                               │
         ▼                               ▼
Dataset preprocessing              Synthetic data
         │                               │
         ▼                               ▼
GLiNER conversion                 GLiNER conversion
         │                               │
         ├───────────────┬───────────────┤
         ▼               ▼               ▼
   Silver-only        Combined      Synthetic-only
   fine-tuning       fine-tuning     fine-tuning
         │               │               │
         └───────────────┼───────────────┘
                         ▼
                     Evaluation
                         ▲
                         │
                Gold-standard dataset
```

When using the provided synthetic datasets, the synthetic data generation step can be skipped.

---

## Reproducibility

The `requirements.txt` file contains the additional dependencies required by the scripts in this repository.

To document the complete Python environment after successfully configuring the Sustainability ENGAGE framework and its dependencies, use:

```bash
pip freeze > requirements_full.txt
```

Alternatively, export the Conda environment:

```bash
conda env export > environment.yml
```

These files can be used to document the installed package versions and support the reproduction of the experiments.

When reproducing the experiments on a different system, ensure that the PyTorch version and CUDA support are compatible with the available hardware.

---

## Notes

- This repository contains scripts developed or modified specifically for the thesis rather than the complete Sustainability ENGAGE framework.
- Unmodified framework components, configuration files, and supporting utilities can be obtained from the [original Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage).
- The original experiments were conducted within the Sustainability ENGAGE framework; the standalone commands may require additional configuration.
- Some scripts rely on the original project's directory structure and may require adjustments when executed independently.
- The `requirements.txt` file contains additional dependencies and does not replace the installation of the original Sustainability ENGAGE framework.
- PyTorch should be installed separately according to the available hardware and NVIDIA driver.
- The example commands use Linux shell syntax and assume access to a CUDA-compatible GPU for model fine-tuning.
- Input and output paths, dependencies, GPU settings, and experiment parameters should be adjusted according to the local computing environment.
- A running Qwen inference server is only required when generating new synthetic data.

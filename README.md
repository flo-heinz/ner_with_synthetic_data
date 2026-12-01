# Improving Domain-specific NER with Synthetic Data

This repository provides code and datasets for the master's thesis **Improving Domain-specific NER with Synthetic Data**.

The thesis investigates whether **synthetic training data** generated using `Qwen/Qwen3-4B-Instruct-2507` can improve **named entity recognition (NER)** in scientific publications related to renewable energy, biodiversity, and environmental sustainability.

Using GLiNER with the pretrained `numind/NuNerZero_span` checkpoint, three fine-tuning approaches are compared: **silver-annotated data**, **synthetic data**, and **combined training data**. The experiments cover 16 domain-specific entity categories and investigate different few-shot prompting strategies, dataset sizes, and annotation guidelines.

This work builds on the [Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage), which provides the underlying NLP framework and supporting components used in the experiments.

This repository contains scripts developed or modified specifically for the thesis rather than the complete Sustainability ENGAGE framework.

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
│   ├── create_gliner_training_data_with_negatives.py
│   └── create_gliner_training_data_with_syn.py
├── data_visualization/
│   ├── plot_entity_distribution.py
│   ├── plot_classwise_f1.py
│   ├── plot_synthetic_entity_diversity.py
│   └── plot_synthetic_quantity.py
├── experiment/
│   └── analyze_data_statistics.py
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

| Directory | Description |
|---|---|
| `Evaluation/` | Evaluation of baseline and fine-tuned models. |
| `data/` | Raw, silver-annotated, and gold-standard datasets. |
| `data_conversion/` | Conversion of silver-annotated and synthetic data into GLiNER-compatible training examples, with an optional converter retaining sentence-level negative examples. |
| `data_visualization/` | Visualization of entity distributions, lexical diversity, and NER evaluation results. |
| `experiment/` | Descriptive comparison of sentence lengths, entity lengths, and annotation counts across silver-annotated and synthetic data. |
| `finetuning/` | Fine-tuning using silver-annotated, synthetic, or combined data. |
| `synthetic_data/` | Generated synthetic NER datasets. |
| `synthetic_data_generation/` | Synthetic data generation with and without annotation guidelines. |
| `requirements.txt` | Additional Python dependencies. |

### Datasets

- `data/raw/` — Raw data and a script for DOI-based deduplication.
- `data/silver/` — Silver-annotated data (`.tar.gz` archive).
- `data/gold/` — Gold-standard annotations in Hugging Face Datasets format.

The silver-annotated dataset is used for training, while the gold-standard dataset is used exclusively for evaluation. DOI-based deduplication was performed to prevent publication-level overlap.

### Synthetic Datasets

- `with_guidelines/` — Datasets generated with annotation guidelines using 6, 8, and 10 few-shot examples.
- `without_guidelines/few_shot_experiment/` — Datasets generated without guidelines using 6, 8, and 10 few-shot examples, targeting 250 entity mentions per category.
- `without_guidelines/example_size_experiment/` — Datasets generated using eight-shot prompting, targeting 200, 400, 600, or 800 entity mentions per category.

---

## How to Use

### 1. Clone the Repositories

Clone this thesis repository:

```bash
git clone https://github.com/<your-username>/<repo-name>.git
```

Clone or obtain the original [Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage):

```bash
git clone https://gitlab.uzh.ch/LiRI/projects/engage.git
```

Access to the original project may require appropriate permissions.

### 2. Set Up the Environment

Create and activate a Conda environment:

```bash
conda create -n engage-ner python=3.11 -y
conda activate engage-ner
```

Install the original Sustainability ENGAGE framework from its root directory:

```bash
cd /path/to/engage
pip install -e .
```

Install the additional dependencies from this thesis repository:

```bash
cd /path/to/thesis-repository
pip install -r requirements.txt
```

The additional dependencies include `gliner`, `protobuf`, `zshot`, `openai`, `datasets`, `evaluate`, and `json2xml`.

#### PyTorch and CUDA Compatibility

If GPU compatibility issues occur, reinstall PyTorch with the appropriate CUDA support. For CUDA 12.6, use:

```bash
pip uninstall -y torch torchvision torchaudio

pip install torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu126
```

For other CUDA configurations, consult the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Check dependency compatibility and GPU availability:

```bash
pip check
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Prepare the Datasets

- Extract the silver-annotated dataset from `data/silver/`.
- Ensure that the gold-standard dataset contains its Arrow and metadata files.
- If starting from the raw data, perform DOI-based deduplication using the provided script.

The original experiments use datasets stored under `data/local/ner/` within the Sustainability ENGAGE project.

Adjust dataset paths and project-root resolution where necessary. The following examples use script paths relative to this thesis repository and absolute dataset paths.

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

The server provides an OpenAI-compatible API at `http://localhost:8000/v1`.

Keep the server running in a separate terminal. Adjust GPU settings and context length according to the available hardware and prompt length.

This step can be skipped when using the provided synthetic datasets.

### 5. Generate Synthetic Data

From the thesis repository root, run one of the following scripts.

**Without annotation guidelines:**

```bash
python synthetic_data_generation/synthetic_data-base_prompt.py \
  --synthetic_entities_per_label 250 \
  --temperature 0.8 \
  --few_shot_sentence_count 8 \
  --max_entity_occurrences 5 \
  --output_file synthesized_data_8shot_250_initial_prompt.json
```

**With annotation guidelines:**

```bash
python synthetic_data_generation/synthetic_data-guidelines_improved.py \
  --synthetic_entities_per_label 250 \
  --temperature 0.8 \
  --few_shot_sentence_count 8 \
  --max_entity_occurrences 5 \
  --output_file synthesized_data_8shot_250_guidelines.json
```

Adjust the generation parameters, reference dataset paths, and output filenames according to the desired experiment. Both prompting approaches require at least one entity of the target category per sentence; the resulting synthetic training datasets contain only sentence-level positive examples.

### 6. Convert the Training Data

Convert the datasets into the GLiNER-compatible training format.

**Silver-annotated data (positive examples only):**

```bash
python data_conversion/create_gliner_training_data.py \
  --input-dir /path/to/engage/data/local/ner/outputs/engage-ft-auto-filtered \
  --output-file /path/to/engage/data/local/ner/gliner_training_data_filtered/data.json
```

The original converter retains only sentences with at least one valid entity annotation. This matches the positive-only inclusion criterion of the synthetic datasets used in the thesis experiments.

**Silver-annotated data (including negative examples):**

```bash
python data_conversion/create_gliner_training_data_with_negatives.py \
  --input-dir /path/to/engage/data/local/ner/outputs/engage-ft-auto-filtered \
  --output-file /path/to/engage/data/local/ner/gliner_training_data_with_negatives/data.json
```

This alternative converter retains sentences with valid tokens even when no valid entity annotations are available, representing them with an empty `ner` list (`"ner": []`). Positive and negative examples are counted separately. The separate output path preserves the original positive-only dataset.

This option supports additional experiments investigating the effect of sentence-level negative examples. Empty annotations do not necessarily indicate genuinely entity-free sentences, since automatic annotations may be incomplete. The converter cannot recover sentences removed during upstream preprocessing.

**Synthetic data:**

```bash
python data_conversion/create_gliner_training_data_with_syn.py \
  --input-file /path/to/engage/data/local/ner/synthesized_data_8shot_250_initial_prompt.json \
  --output-file /path/to/engage/data/local/ner/synthesized_data_filtered_8shot_250_initial_prompt.json
```

Replace the input and output paths with the actual dataset locations.

### 7. Fine-Tune the Model

The fine-tuning scripts use the pretrained `numind/NuNerZero_span` checkpoint.

**Silver-annotated fine-tuning:**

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

The silver-annotated experiments use training fractions of `0.2`, `0.4`, `0.6`, `0.8`, and `1.0`. For an additional experiment including negative examples, use the output of `create_gliner_training_data_with_negatives.py` as `--train_files` and select a separate model output directory.

**Synthetic-only fine-tuning:**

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

**Combined silver and synthetic fine-tuning:**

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

The main combined experiment uses **20% silver-annotated data and 200 targeted synthetic entity mentions per category**, generated using the eight-shot baseline prompt. Select the corresponding converted synthetic dataset.

Adjust the training parameters, GPU settings, and output directories for each experiment.

### 8. Evaluate the Model

Evaluation uses the gold-standard dataset and the Sustainability ENGAGE evaluation pipeline. The required additional packages are included in `requirements.txt`.

From the original Sustainability ENGAGE project root:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 \
python -m engage_nlp.components.ner.evaluate \
  --config src/engage_nlp/components/ner/configs/evaluation_gliner.yaml \
  --model /path/to/finetuned_model
```

Use `--model baseline` to evaluate the pretrained baseline model.

Ensure that the evaluation configuration points to the gold-standard dataset and that the modified evaluation script is integrated into the original framework where necessary.

The evaluation pipeline calculates precision, recall, and F1 score. The thesis reports mean overall evaluation metrics across selected evaluation blocks, with the number of blocks depending on the experiment.

### 9. Visualize the Results

The `data_visualization/` directory contains scripts for reproducing selected figures presented in the thesis.

| Script | Description |
|---|---|
| `plot_entity_distribution.py` | Visualizes total and distinct entity counts per category in the silver-annotated subset. |
| `plot_classwise_f1.py` | Visualizes category-specific mean F1-scores and sample standard deviations across evaluation blocks for one or more configurations. |
| `plot_synthetic_entity_diversity.py` | Compares distinct entity expressions across the 6-shot, 8-shot, and 10-shot baseline and guideline-informed configurations. |
| `plot_synthetic_quantity.py` | Compares overall precision, recall, and F1-scores across different quantities of synthetic data. |

Run the following commands from the thesis repository root, adjusting the input paths to the actual dataset locations.

**Entity distribution:**

```bash
python data_visualization/plot_entity_distribution.py --input_dir /path/to/engage-ft-auto-preprocessed_raw_data --output_path figures/silver_entity_distribution.png
```

**Category-specific mean F1-scores and standard deviations:**

```bash
python data_visualization/plot_classwise_f1.py --output_path figures/classwise_f1.png
```

**Lexical diversity of synthetic data:**

```bash
python data_visualization/plot_synthetic_entity_diversity.py --input_dir /path/to/parent_directory --output_path figures/synthetic_entity_diversity.png
```

The input directory must contain the `base_prompt/` and `with_guidelines/` subfolders with the corresponding 6-shot, 8-shot, and 10-shot JSON files. Adjust the paths in the script if the datasets are organized differently.

**Influence of synthetic data quantity:**

```bash
python data_visualization/plot_synthetic_quantity.py --output_path figures/synthetic_quantity.png
```

The evaluation scores for the classwise F1 and synthetic quantity plots are defined directly in the respective scripts. Update these values with the corresponding evaluation results when reproducing other configurations. The visualization scripts require Matplotlib and, where applicable, NumPy.

---

### 10. Analyze Data Statistics

The `experiment/analyze_data_statistics.py` script compares the full silver-annotated subset, its positive-only version, and the selected synthetic data.

From the thesis repository root, run:

```bash
python experiment/analyze_data_statistics.py --silver /path/to/gliner_training_data_with_negatives/data.json --synthetic /path/to/synthesized_data_8shot_200_base_prompt.json
```

Provide the full silver-annotated subset containing both sentence-level positive and negative examples. The script derives the positive-only subset by excluding records with empty annotation lists. It supports GLiNER-compatible annotations with inclusive ending token indices and original synthetic annotations with exclusive ending token indices.

The analysis reports descriptive statistics, including mean sentence length, mean annotated entity length, and mean number of entity annotations per sentence. Token lengths are based on the stored token sequences. These statistics do not establish the actual span-level negative-to-positive ratios used during GLiNER fine-tuning.

---

## Notes

- Unmodified framework components, configuration files, and supporting utilities can be obtained from the [original Sustainability ENGAGE project](https://gitlab.uzh.ch/LiRI/projects/engage).
- The original experiments were conducted within the Sustainability ENGAGE framework. Standalone execution may require adjustments to project-root resolution and dataset paths.
- The `requirements.txt` file contains additional dependencies and does not replace the original framework installation.
- PyTorch versions, GPU settings, and experiment parameters should be adjusted according to the local computing environment.
- The Qwen inference server is only required when generating new synthetic data.

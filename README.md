# LLM Benchmarking Harness with 4-bit Quantization

A **memory-optimized Python harness** for sequential, large-scale LLM benchmarking. This tool utilizes Hugging Face models, the industry-standard `lm-evaluation-harness`, and **4-bit quantization** with aggressive GPU memory management to run evaluations efficiently on resource-constrained hardware.

---

##  Key Features and Technical Highlights

This project demonstrates core skills in LLM MLOps, optimization, and system engineering:

* **Performance Optimization:** Implementation of **4-bit NF4 quantization** via `bitsandbytes` to facilitate low-memory, large-scale inference and benchmarking (e.g., 7B+ parameter models on a single GPU).
* **Engineering Rigor:** Features **sequential execution** with systematic and aggressive **GPU memory cleanup** (`torch.cuda.empty_cache()` and `gc.collect()`) between models, ensuring stable execution and preventing Out-of-Memory (OOM) errors.
* **Reproducible Automation (MLOps):** Built as a **Command-Line Interface (CLI)** using Python's `argparse` for flexible model selection and automated execution, delivering structured, repeatable results.
* **Standard Tooling:** Leverages **PyTorch**, **Hugging Face Transformers**, and the widely-used **`lm-evaluation-harness`** for standardized, academic-grade evaluation metrics (MMLU subset).

---

##  Setup and Installation

This project relies on a dedicated Conda environment for maximum reproducibility.

### 1. Environment Setup

Use the provided `environment.yml` file to create the necessary Conda environment:

```bash
# 1. Create the environment from the file
conda env create -f environment.yml

# 2. Activate the new environment
conda activate mmlu_eval


### 2. Running the Evaluation

The script evaluates one or more specified Hugging Face models on a defined subset of the **MMLU** (Massive Multitask Language Understanding) benchmark tasks.

Provide the Hugging Face model IDs (owner/model-name) as space-separated arguments:

```bash
python main.py \
  --model_names meta-llama/Llama-2-7b-hf mistralai/Mistral-7B-v0.1 \
  --output_dir ./eval_results

## Example Results and Output

The script prints real-time status updates, including GPU memory usage and sequential progress. All final scores are aggregated and saved to a single CSV file in the specified output directory (e.g., `eval_results/mmlu_results_all_models.csv`).

## License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
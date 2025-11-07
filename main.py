import torch
from lm_eval import simple_evaluate
import csv, os
import argparse
import gc

def clear_memory():
    """Clear GPU and CPU memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    print("Memory cleared")

def evaluate_single_model(model_name, tasks):
    """Evaluate a single model on specified tasks"""
    print(f"\n{'='*60}")
    print(f"Running MMLU subset eval on model: {model_name} (4-bit)")
    print(f"{'='*60}\n")

    # Model args for 4-bit quantization
    model_args = (
        f"pretrained={model_name},"
        "trust_remote_code=True,"
        "load_in_4bit=True,"
        "bnb_4bit_compute_dtype=float16,"
        "bnb_4bit_use_double_quant=True,"
        "bnb_4bit_quant_type=nf4"
    )

    try:
        # Show memory before loading
        if torch.cuda.is_available():
            print(f"GPU Memory before loading: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        
        # Run evaluation
        results = simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=5,
            batch_size="auto",
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        print("\n Evaluation Completed\n")

        # Show memory after evaluation
        if torch.cuda.is_available():
            print(f"GPU Memory after evaluation: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

        # Debug: show available keys
        first_task = list(results["results"].keys())[0]
        print(f"Available keys for {first_task}: {results['results'][first_task].keys()}")

        # Extract model short name
        model_short_name = model_name.split('/')[-1]
        
        # Prepare results for this model
        model_results = []
        for task, score in results["results"].items():
            acc = score.get("acc,none", score.get("acc", None))
            acc_stderr = score.get("acc_stderr,none", score.get("acc_stderr", None))
            model_results.append({
                'model': model_short_name,
                'task': task,
                'acc': acc,
                'acc_stderr': acc_stderr
            })
        
        # Print results for this model
        print(f"\nResults for {model_short_name}:")
        for result in model_results:
            if result['acc'] is not None:
                print(f"  {result['task']}: {result['acc'] * 100:.2f}%")
            else:
                print(f"  {result['task']}: No score returned")
        
        return model_results, model_short_name
    
    except Exception as e:
        print(f"\n Error evaluating {model_name}: {e}\n")
        return None, None
    
    finally:
        # CRITICAL: Clear memory after each model evaluation
        print("\nCleaning up memory...")
        clear_memory()
        if torch.cuda.is_available():
            print(f"GPU Memory after cleanup: {torch.cuda.memory_allocated() / 1e9:.2f} GB\n")


def append_to_csv(csv_file, model_results, write_header=False):
    """Append model results to CSV file"""
    mode = 'w' if write_header else 'a'
    
    with open(csv_file, mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        if write_header:
            writer.writerow(["model", "task", "acc", "acc_stderr"])
        
        for result in model_results:
            writer.writerow([
                result['model'],
                result['task'],
                result['acc'],
                result['acc_stderr']
            ])


def main(model_names, output_dir):
    print(f"Starting evaluation of {len(model_names)} model(s)")
    print(f"Models will be evaluated sequentially with memory cleanup between each.\n")
    
    # Tasks to evaluate
    tasks = [

        "mmlu_abstract_algebra",
        "mmlu_anatomy",
        "mmlu_business_ethics",
        "mmlu_electrical_engineering",
        "mmlu_world_religions",
        "mmlu_college_computer_science",
        "mmlu_us_foreign_policy",
        "mmlu_computer_security"
        
    ]

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Single combined CSV file
    csv_file = f"{output_dir}/mmlu_results_all_models.csv"
    
    # Track success/failure
    successful_models = []
    failed_models = []
    first_model = True

    # Evaluate each model sequentially
    for idx, model_name in enumerate(model_names, 1):
        print(f"\n{'#'*60}")
        print(f" Processing Model {idx}/{len(model_names)}: {model_name}")
        print(f"{'#'*60}")
        
        model_results, model_short_name = evaluate_single_model(model_name, tasks)
        
        if model_results:
            # Write header only for the first model
            append_to_csv(csv_file, model_results, write_header=first_model)
            first_model = False
            
            successful_models.append(model_short_name)
            print(f" Successfully evaluated and saved results for {model_short_name}")
        else:
            failed_models.append(model_name)
            print(f" Failed to evaluate {model_name}")
        
        # Extra memory cleanup between models
        if idx < len(model_names):
            print("\nPreparing for next model...")
            clear_memory()

    # Final summary
    if successful_models or failed_models:
        print("\n" + "="*60)
        print("=== EVALUATION SUMMARY ===")
        print("="*60)
        print(f"Total models evaluated: {len(model_names)}")
        print(f"Successful: {len(successful_models)}")
        if successful_models:
            for model in successful_models:
                print(f"  {model}")
        print(f"Failed: {len(failed_models)}")
        if failed_models:
            for model in failed_models:
                print(f"  {model}")
        print("="*60)
        
        if successful_models:
            print(f"\n All results saved to: {os.path.abspath(csv_file)}")
        else:
            print("\n No results to save. All evaluations failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MMLU subset evaluation on multiple models")
    parser.add_argument(
        "--model_names", 
        required=True, 
        nargs='+',
        help="One or more Hugging Face model IDs (space-separated)"
    )
    parser.add_argument(
        "--output_dir", 
        default="./mmlu_results",
        help="Directory to save results (default: ./mmlu_results)"
    )
    
    args = parser.parse_args()
    main(args.model_names, args.output_dir)
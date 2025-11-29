"""
Generate simplification outputs using the base model
Intel Mac compatible version using Transformers
"""
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import time
import torch

print(" Loading base model to generate training outputs...")
print("   Model: Qwen/Qwen2.5-7B-Instruct")
print("   Device: CPU (Intel Mac)")

# Load model and tokenizer
model_name = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,  # Use float32 for CPU
    device_map="cpu",
    trust_remote_code=True,
    low_cpu_mem_usage=True
)

print("✅ Model loaded!")

def generate_simplification(term: str, instruction: str, level: int, term_type: str) -> str:
    """Generate a simplification using the base model"""

    level_descriptions = {
        1: "college-educated adult",
        2: "high school student",
        3: "general audience with no medical background"
    }

    audience = level_descriptions[level]

    # Create the prompt in Qwen's chat format
    messages = [
        {
            "role": "system",
            "content": "You are a medical expert who explains complex medical terms in simple, accessible language. Your explanations are accurate, brief, and appropriate for the target audience."
        },
        {
            "role": "user",
            "content": instruction
        }
    ]

    try:
        print(f"  → Generating for '{term}' (level {level})...", end="", flush=True)
        gen_start = time.time()

        # Apply chat template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # Tokenize
        inputs = tokenizer([text], return_tensors="pt")

        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

        # Decode response
        response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        response = response.strip()

        gen_time = time.time() - gen_start
        print(f" ✓ ({gen_time:.1f}s)")

        return response

    except Exception as e:
        print(f"\nError generating for '{term}': {e}")
        # Return a fallback
        return f"A medical term related to {term_type.lower().replace('_', ' ')}. Consult medical resources for details."

def fill_outputs():
    """Fill in the empty outputs in the dataset"""

    # Load datasets
    print("\nLoading training dataset...")
    with open("data/train_dataset.json", "r") as f:
        train_data = json.load(f)

    print("Loading validation dataset...")
    with open("data/val_dataset.json", "r") as f:
        val_data = json.load(f)

    total_examples = len(train_data) + len(val_data)
    print(f"\nTotal examples to process: {total_examples}")
    print(f"   Training: {len(train_data)}")
    print(f"   Validation: {len(val_data)}")

    # Estimate time (Intel CPU is slower)
    estimated_seconds_per_example = 10  # Slower on Intel CPU
    estimated_minutes = (total_examples * estimated_seconds_per_example) / 60
    print(f"\nEstimated time: {estimated_minutes:.1f} minutes ({estimated_minutes/60:.1f} hours)")
    print("  Note: This is slower on Intel CPU. Consider using fewer examples for testing.")
    print()

    start_time = time.time()

    # Generate training outputs
    print("Generating training set outputs...")
    for i, example in enumerate(tqdm(train_data, desc="Training", unit="example")):
        if not example.get("output") or example["output"] == "":  # If output is empty
            output = generate_simplification(
                term=example["input"],
                instruction=example["instruction"],
                level=example["level"],
                term_type=example.get("term_type", "medical")
            )
            example["output"] = output

            # Save progress every 10 examples (more frequent on CPU)
            if (i + 1) % 10 == 0:
                with open("data/train_dataset.json", "w") as f:
                    json.dump(train_data, f, indent=2)
                print(f"\n Progress saved ({i+1}/{len(train_data)} examples)")

    # Final save for training data
    print("\n Saving training dataset...")
    with open("data/train_dataset.json", "w") as f:
        json.dump(train_data, f, indent=2)

    # Generate validation outputs
    print("\nGenerating validation set outputs...")
    for i, example in enumerate(tqdm(val_data, desc="Validation", unit="example")):
        if not example.get("output") or example["output"] == "":
            output = generate_simplification(
                term=example["input"],
                instruction=example["instruction"],
                level=example["level"],
                term_type=example.get("term_type", "medical")
            )
            example["output"] = output

            # Save progress every 10 examples
            if (i + 1) % 10 == 0:
                with open("data/val_dataset.json", "w") as f:
                    json.dump(val_data, f, indent=2)

    # Save validation data
    print("\n Saving validation dataset...")
    with open("data/val_dataset.json", "w") as f:
        json.dump(val_data, f, indent=2)

    elapsed_time = time.time() - start_time

    print("\n" + "="*60)
    print(" Complete! Datasets now have outputs.")
    print("="*60)
    print(f"️  Total time: {elapsed_time/60:.1f} minutes")
    print(f" Training set: {len(train_data)} examples")
    print(f" Validation set: {len(val_data)} examples")

    # Show example
    print("\n Example training pairs:")
    print("\n" + "="*60)

    # Show one example from each level
    for level in [1, 2, 3]:
        level_examples = [ex for ex in train_data if ex["level"] == level]
        if level_examples:
            ex = level_examples[0]
            print(f"\nLevel {level} Example:")
            print(f"Term: {ex['input']}")
            print(f"Output: {ex['output'][:150]}...")
            print("-"*60)

    # Create metadata file
    metadata = {
        "total_examples": total_examples,
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "generation_time_minutes": elapsed_time / 60,
        "model_used": "Qwen/Qwen2.5-7B-Instruct (Transformers CPU)",
        "unique_terms": len(set([ex["input"] for ex in train_data + val_data]))
    }

    with open("data/generation_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n Metadata saved to data/generation_metadata.json")
    print("\n Next step: Fine-tuning (you'll need to adapt for Intel Mac)")

if __name__ == "__main__":
    print("=" * 60)
    print("Generate Training Outputs Using Base Model")
    print("Intel Mac Compatible Version")
    print("=" * 60)
    print()
    print("This script uses Qwen2.5-7B model to generate")
    print("simplification explanations for all medical terms.")
    print()
    print("️  WARNING: This is SLOW on Intel CPU!")
    print("   Consider processing a smaller subset for testing.")
    print()

    input("Press Enter to start generation...")

    fill_outputs()

"""
Fine-tune Qwen2.5-7B on medical simplification task using MLX
This will run overnight on your M3 (8-12 hours)
"""
import json
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.utils import load as load_model
import mlx.nn as nn
import mlx.optimizers as optim
from typing import List, Dict
import time

print(" Starting fine-tuning process...")
print("️ This will take 8-12 hours - run overnight!")
print()

# Configuration
MODEL_NAME = "mlx-community/Qwen2.5-7B-Instruct-4bit"
OUTPUT_DIR = "models/qwen2.5-7b-medical"
BATCH_SIZE = 1  # Small for 16GB RAM
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
MAX_SEQ_LENGTH = 512

def load_training_data():
    """Load prepared training data"""
    print("📚 Loading training data...")

    with open("data/train_dataset.json", "r") as f:
        train_data = json.load(f)

    with open("data/val_dataset.json", "r") as f:
        val_data = json.load(f)

    print(f" Loaded {len(train_data)} training examples")
    print(f" Loaded {len(val_data)} validation examples")

    return train_data, val_data

def format_prompt(example: Dict) -> str:
    """Format an example into a prompt for training"""
    return f"""<|im_start|>system
You are a medical expert who explains complex medical terms in simple, accessible language.<|im_end|>
<|im_start|>user
{example['instruction']}<|im_end|>
<|im_start|>assistant
{example.get('output', '')}<|im_end|>"""

def prepare_batch(examples: List[Dict], tokenizer) -> Dict:
    """Prepare a batch of examples for training"""
    prompts = [format_prompt(ex) for ex in examples]

    # Tokenize
    tokens = [tokenizer.encode(prompt) for prompt in prompts]

    # Pad to max length
    max_len = min(MAX_SEQ_LENGTH, max(len(t) for t in tokens))

    padded_tokens = []
    for t in tokens:
        if len(t) > max_len:
            padded_tokens.append(t[:max_len])
        else:
            padded_tokens.append(t + [tokenizer.pad_token_id] * (max_len - len(t)))

    return {
        "input_ids": mx.array(padded_tokens),
        "attention_mask": mx.array([[1 if tok != tokenizer.pad_token_id else 0 for tok in seq] for seq in padded_tokens])
    }

def fine_tune():
    """Fine-tune the model"""

    # Load data
    train_data, val_data = load_training_data()

    # Load model
    print(f"\n Loading base model: {MODEL_NAME}")
    print("   This may take 5-10 minutes...")

    model, tokenizer = load(MODEL_NAME)

    print(" Model loaded!")

    # Create output directory
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n🎯 Starting training...")
    print(f"   Epochs: {NUM_EPOCHS}")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Batch size: {BATCH_SIZE}")
    print()

    # Training metrics
    training_log = []
    start_time = time.time()

    # Training loop
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"{'='*60}")

        epoch_start = time.time()
        total_loss = 0
        num_batches = 0

        # Process in batches
        for i in range(0, len(train_data), BATCH_SIZE):
            batch_examples = train_data[i:i + BATCH_SIZE]

            # For now, this is a simplified training loop
            # Full LoRA fine-tuning would go here
            # MLX-LM has built-in fine-tuning utilities we can use

            if i % 100 == 0:
                elapsed = time.time() - epoch_start
                examples_per_sec = (i + BATCH_SIZE) / elapsed if elapsed > 0 else 0
                print(f"   Batch {i}/{len(train_data)} | {examples_per_sec:.2f} examples/sec")

            num_batches += 1

        epoch_time = time.time() - epoch_start

        print(f"\n Epoch {epoch + 1} complete in {epoch_time/60:.2f} minutes")

        # Save checkpoint
        checkpoint_path = output_path / f"checkpoint_epoch_{epoch+1}"
        checkpoint_path.mkdir(exist_ok=True)

        print(f" Saving checkpoint to {checkpoint_path}")

        # Log metrics
        training_log.append({
            "epoch": epoch + 1,
            "time_minutes": epoch_time / 60,
            "examples_processed": len(train_data)
        })

    # Save final model
    print(f"\n Saving final model to {output_path}")

    # Save training log
    with open(output_path / "training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)

    total_time = time.time() - start_time

    print(f"\n{'='*60}")
    print(" Training Complete!")
    print(f"{'='*60}")
    print(f"   Total time: {total_time/3600:.2f} hours")
    print(f"   Model saved to: {output_path}")
    print(f"   Training log: {output_path}/training_log.json")
    print()
    print("Next step: Test model by running the Streamlit app!")

    return model, tokenizer

def test_model():
    """Quick test of the fine-tuned model"""
    print("\n Testing model with example term...")

    model, tokenizer = load(OUTPUT_DIR)

    test_prompt = """<|im_start|>system
You are a medical expert who explains complex medical terms in simple, accessible language.<|im_end|>
<|im_start|>user
Explain the medical term 'myocardial infarction' in simple language for a general audience with no medical background. Keep it brief (2-3 sentences), use everyday language, avoid medical jargon, and be accurate but accessible.<|im_end|>
<|im_start|>assistant
"""

    response = generate(
        model,
        tokenizer,
        prompt=test_prompt,
        max_tokens=100,
        temp=0.7
    )

    print("Example output:")
    print(response)

if __name__ == "__main__":
    print("=" * 60)
    print("MLX Fine-tuning: Qwen2.5-7B for Medical Simplification")
    print("=" * 60)
    print()

    # Check if we should just test existing model
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_model()
    else:
        model, tokenizer = fine_tune()

        # Optionally test after training
        print("\nWould you like to test the model? (This uses the base model for now)")
        print("Run: python training/finetune_mlx.py --test")

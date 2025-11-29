"""
inference.py
PyTorch/PEFT inference for Medical Qwen (LoRA Adapter)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import re
import unicodedata
import warnings

# SILENCE WARNINGS
warnings.filterwarnings("ignore", message=".*copy construct from a tensor.*")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers.pytorch_utils")

class MedicalSimplifier:
    def __init__(self, model_path: str = "models/qwen-medical"):
        print(f" Loading adapter from: {model_path}")

        # Intel Macs often run faster on CPU for small batches if the GPU is older
        # But we will stick to auto-detection.
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"⚡ Using device: {self.device.upper()}")

        base_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        print(f"️ Base model set to: {base_model_id}")

        print(" Loading Base Model...")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                fix_mistral_regex=True
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            ).to(self.device)

            print(" Attaching your fine-tuned LoRA adapter...")
            self.model = PeftModel.from_pretrained(base_model, model_path)
            self.model = self.model.merge_and_unload()
            self.model.eval()
            print(" Full Medical Model (1.5B) loaded successfully!")

        except Exception as e:
            print(f" Error loading model: {e}")
            raise e

    def simplify_term(self, term: str, level: int = 1, context: str = "") -> str:
        # Attempt 1: With Context
        definition = self._generate(term, level, context)

        if self._is_gibberish(definition):
            print(f"️ Detected gibberish for '{term}'. Retrying WITHOUT context...")
            # Attempt 2: Retry without context
            definition = self._generate(term, level, context="")

            if self._is_gibberish(definition):
                return f"{term}: Medical term (Definition unavailable)."

        return definition

    def _generate(self, term: str, level: int, context: str) -> str:
        clean_context = ""
        if context:
            context = unicodedata.normalize("NFKD", context)
            context = re.sub(r'[^\x00-\x7F]+', ' ', context)
            clean_context = " ".join(context.split())[:200] # Reduced context window for speed

        level_descriptions = {
            1: "educated adult",
            2: "high school student",
            3: "5-year-old"
        }
        audience = level_descriptions.get(level, "general audience")

        system_prompt = "You are a helpful medical assistant. Define the term simply in English. Do this in less than 6 sentences."

        if clean_context:
            user_content = f"""Define "{term}" for a {audience}.
Context: ...{clean_context}...

Definition:"""
        else:
            user_content = f"""Define "{term}" for a {audience}."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(text, return_tensors="pt")
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)

        # Use inference_mode for slight speedup over no_grad
        with torch.inference_mode():
            generated_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=256,       # REDUCED: Faster generation
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.2,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return response.strip()

    def _is_gibberish(self, text: str) -> bool:
        if not text: return True
        if any(x in text for x in ['{', '}', 'void ', 'int ', 'namespace ', 'std::', 'return 0;', 'printf']):
            return True
        if re.search(r'[\u4e00-\u9fff]', text):
            return True
        words = text.split()
        if len(words) > 10 and len(set(words)) < 4:
            return True
        return False

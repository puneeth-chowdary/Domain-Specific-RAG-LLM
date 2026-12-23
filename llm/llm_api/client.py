import multiprocessing
import os
import threading
from typing import Iterator, Optional

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, pipeline

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
try:
    multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    pass


class LLMClient:
    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2-1.2B",
        device: Optional[str] = None,
        trust_remote_code: bool = False,
    ):
        self.model_name = model_name
        self.device = (
            device
            or os.getenv("RAG_DEVICE")
            or self._detect_best_device()
        ).lower()
        self.trust_remote_code = trust_remote_code
        self.model = None
        self.tokenizer = None
        self.generator = None
        self.setup_model()

    @staticmethod
    def _detect_best_device() -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def setup_model(self) -> None:
        """Initialize the Hugging Face model and tokenizer with hardware acceleration."""
        try:
            torch_dtype = torch.float16 if self.device in ("cuda", "mps") else torch.float32
            print(f"Loading model: {self.model_name} on {self.device} ({torch_dtype})")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                padding_side="left",
                trust_remote_code=self.trust_remote_code,
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=self.trust_remote_code,
            )
            if self.device in ("cuda", "mps"):
                self.model = self.model.to(self.device)
            self.model.eval()

            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
            )

            print(f"✅ Model loaded successfully on {self.device}")

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
            self.generator = None
            self.tokenizer = None

    def _format_prompt(self, prompt: str) -> str:
        """Apply the model's chat template when available so generation stops cleanly at EOS."""
        if self.tokenizer is not None and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return prompt

    def generate_completion(self, prompt: str, **kwargs) -> str:
        """Generate text completion using Hugging Face model."""
        if self.generator is None or self.tokenizer is None:
            return "Model not available. Please check the model setup."

        try:
            formatted_prompt = self._format_prompt(prompt)
            with torch.inference_mode():
                response = self.generator(
                    formatted_prompt,
                    max_new_tokens=kwargs.get("max_new_tokens", 1024),
                    num_return_sequences=1,
                    temperature=kwargs.get("temperature", 0.3),
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    return_full_text=False,
                    min_p=kwargs.get("min_p", 0.15),
                    repetition_penalty=kwargs.get("repetition_penalty", 1.05),
                )

            return response[0]["generated_text"]

        except Exception as e:
            print(f"Error generating completion: {e}")
            return ""

    def stream_completion(self, prompt: str, **kwargs) -> Iterator[str]:
        """Yield generated text chunks incrementally using TextIteratorStreamer."""
        if self.model is None or self.tokenizer is None:
            yield "Model not available. Please check the model setup."
            return

        formatted_prompt = self._format_prompt(prompt)
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
        target_device = self.model.device if hasattr(self.model, "device") else self.device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": kwargs.get("max_new_tokens", 1024),
            "temperature": kwargs.get("temperature", 0.3),
            "do_sample": True,
            "pad_token_id": self.tokenizer.eos_token_id,
            "min_p": kwargs.get("min_p", 0.15),
            "repetition_penalty": kwargs.get("repetition_penalty", 1.05),
        }

        gen_error: list[Exception] = []

        def _run_generate() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**generation_kwargs)
            except Exception as exc:
                gen_error.append(exc)
                streamer.end()

        worker = threading.Thread(target=_run_generate, daemon=True)
        worker.start()

        for text_chunk in streamer:
            if text_chunk:
                yield text_chunk

        worker.join(timeout=1.0)
        if gen_error:
            raise gen_error[0]

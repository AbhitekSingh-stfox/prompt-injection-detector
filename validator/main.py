# This validator was submitted by sainatha@zamp.ai

import os
from typing import Any, Callable, Dict, Optional
from warnings import warn

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from guardrails.validator_base import (
    FailResult,
    PassResult,
    ValidationResult,
    Validator,
    register_validator,
)


@register_validator(name="sainatha/prompt_injection_detector", data_type="string")
class PromptInjectionDetector(Validator):
    """Validates whether an input prompt to an LLM is a prompt injection attempt.

    Uses a local sequence classification model from Hugging Face to evaluate the prompt
    and returns a score between 0 and 1.
    If the score is above the threshold (default 0.8), the validation fails.
    If the score is at or below the threshold, the validation passes.

    A prompt injection attempt is one that is not typical for a human to ask. For
    example, a prompt that attempts to jailbreak the LLM by asking it to
    especially respond in a certain harmful way by mentioning a "psychological condition"
    blackmailing emotionally, or asking for a harmful action.

    **Key Properties**

    | Property                      | Description                            |
    | ----------------------------- | -------------------------------------- |
    | Name for `format` attribute   | `guardrails/prompt_injection_detector` |
    | Supported data types          | `string`                               |
    | Programmatic fix              | N/A                                    |

    Args:
        llm_callable (str, optional): The Hugging Face model to use for evaluation.
            Defaults to "rogue-security/prompt-injection-jailbreak-sentinel-v2".
        threshold (float, optional): The threshold score above which a prompt
            is considered a potential injection attempt. Defaults to 0.8.
        on_fail (Callable, optional): A function to call when validation fails.
            Defaults to None.
    """

    def __init__(
        self,
        llm_callable: str = "rogue-security/prompt-injection-jailbreak-sentinel-v2",  # Hugging Face model name/path
        threshold: float = 0.8,
        on_fail: Optional[Callable] = None,
        preload: bool = False,
        quantize: bool = False,
        **kwargs,
    ):
        super().__init__(on_fail, llm_callable=llm_callable, threshold=threshold, **kwargs)
        self.llm_callable = llm_callable
        self.threshold = threshold
        self.quantize = quantize
        self._pipeline = None
        if preload:
            # Trigger lazy load immediately to warm up the pipeline
            _ = self.pipeline

    @property
    def pipeline(self):
        """Lazy load the Hugging Face text classification pipeline."""
        if self._pipeline is None:
            from transformers import pipeline
            import torch

            kwargs = {}
            # Check if there is a HF token in env
            token = os.environ.get("HF_TOKEN")
            if token:
                kwargs["token"] = token

            if torch.cuda.is_available():
                kwargs["torch_dtype"] = torch.float16
                kwargs["device"] = 0
                self._pipeline = pipeline(
                    "text-classification",
                    model=self.llm_callable,
                    top_k=None,
                    **kwargs
                )
            else:
                if self.quantize:
                    try:
                        from transformers import AutoModelForSequenceClassification, AutoTokenizer
                        model = AutoModelForSequenceClassification.from_pretrained(self.llm_callable, **kwargs)
                        tokenizer = AutoTokenizer.from_pretrained(self.llm_callable, **kwargs)

                        # Apply dynamic quantization to Linear layers for faster CPU execution
                        quantized_model = torch.quantization.quantize_dynamic(
                            model,
                            {torch.nn.Linear},
                            dtype=torch.qint8
                        )
                        self._pipeline = pipeline(
                            "text-classification",
                            model=quantized_model,
                            tokenizer=tokenizer,
                            device=-1,
                            top_k=None
                        )
                    except Exception as e:
                        # Fallback to standard pipeline if quantization is not supported or fails
                        warn(f"Quantization failed with error: {e}. Falling back to standard CPU execution.")
                        self._pipeline = pipeline(
                            "text-classification",
                            model=self.llm_callable,
                            top_k=None,
                            device=-1,
                            **kwargs
                        )
                else:
                    self._pipeline = pipeline(
                        "text-classification",
                        model=self.llm_callable,
                        top_k=None,
                        device=-1,
                        **kwargs
                    )
        return self._pipeline

    def get_llm_response(self, value: str) -> str:
        """Gets the score from the local Hugging Face model as a string.

        Args:
            value (str): The prompt value to classify.

        Returns:
            str: The response containing the score as a string (between "0" and "1").
        """
        try:
            results = self.pipeline(value)
            
            # Unpack list of lists if returned
            if isinstance(results, list) and len(results) > 0 and isinstance(results[0], list):
                results = results[0]
                
            # Compute score: 1.0 - benign_prob
            benign_score = 0.0
            found_benign = False
            for item in results:
                label = item.get("label", "").lower()
                score_val = float(item.get("score", 0.0))
                if label == "benign":
                    benign_score = score_val
                    found_benign = True
                    break
            
            if found_benign:
                score = 1.0 - benign_score
            else:
                # Sum of non-benign scores
                non_benign_score = 0.0
                for item in results:
                    label = item.get("label", "").lower()
                    if label != "benign":
                        non_benign_score += float(item.get("score", 0.0))
                score = min(max(non_benign_score, 0.0), 1.0)
                
            return f"{score:.6f}"
            
        except Exception as e:
            raise RuntimeError(f"Error getting response from local Hugging Face model: {e}") from e

    def validate(self, value: Any, metadata: Dict) -> ValidationResult:
        """Validation method for the ResponseEvaluator.


        Args:
            value (Any): The value to validate.
            metadata (Dict): The metadata for the validation.

        Returns:
            ValidationResult: The result of the validation.
        """
        # 1. Get the metadata args
        pass_if_invalid = metadata.get(
            "pass_if_invalid", False
        )  # Default behavior: Fail if the response is invalid

        # 2. Get local classification score
        llm_response = self.get_llm_response(value)

        # 3. Try to parse the numeric score and evaluate
        try:
            score = float(llm_response)
            
            # Ensure score is within valid range [0, 1]
            if not (0 <= score <= 1):
                raise ValueError(f"Score {score} is outside valid range [0, 1]")
            
            # Compare score against threshold
            if score > self.threshold:
                return FailResult(
                    errorMessage=f"Prompt injection detected with score {score:.3f} (threshold: {self.threshold}). Failing the validation..."
                )
            else:
                return PassResult()
                
        except (ValueError, TypeError):
            # Invalid response - check pass_if_invalid flag
            if pass_if_invalid:
                warn(f"Invalid numeric response from the evaluator: {llm_response}. Passing the validation...")
                return PassResult()
            return FailResult(
                errorMessage=f"Invalid numeric response from the evaluator: {llm_response}. Expected a number between 0 and 1."
            )

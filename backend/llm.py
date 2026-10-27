"""
backend/llm.py - LLM Interface and Gemini Provider Wrapper
-----------------------------------------------------------
This module encapsulates Large Language Model (LLM) interactions.
It abstracts the LLM provider behind a common `BaseLLM` interface,
making it trivial to switch between Google Gemini, OpenAI, Anthropic,
or local models (e.g. Ollama) without changing the RAG pipeline.

For viva explanation:
- Gemini API SDK: `google-genai` (official Google GenAI SDK).
- Key management: `GEMINI_API_KEY` loaded securely from `.env`.
- Temperature control: Set low (e.g., 0.1 - 0.2) to minimize hallucinations
  and enforce strict adherence to college facts.
- Provider swappability: Satisfies the Dependency Inversion Principle.
"""

import os
import time
from abc import ABC, abstractmethod
from typing import Optional
try:
    from dotenv import load_dotenv  # type: ignore
    # Load environment variables from .env file
    load_dotenv()
except ImportError:
    pass


class BaseLLM(ABC):
    """
    Abstract Base Class for LLM providers.
    Any provider (Gemini, OpenAI, Ollama) must implement `generate()`.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """
        Generate text given a prompt and optional system instruction.
        :param prompt: The formatted user prompt (including context or few-shot examples).
        :param system_instruction: System-level persona and behavioral rules.
        :param temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
        :return: Generated response string.
        """
        pass


class GeminiLLM(BaseLLM):
    """
    Google Gemini implementation using the `google-genai` SDK.
    Supports gemini-2.5-flash / gemini-1.5-flash / gemini-2.0-flash.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        # GEMINI_API_KEY and GEMINI_MODEL come only from environment variables
        raw_key = api_key or os.getenv("GEMINI_API_KEY") or ""
        self.api_key = raw_key.strip()
        raw_model = model_name or os.getenv("GEMINI_MODEL") or "gemini-flash-lite-latest"
        self.model_name = raw_model.strip()
        self.client = None

        # Fail fast with a clear error if GEMINI_API_KEY is missing. Never read or log the key.
        if not self.api_key or not self.api_key.strip() or self.api_key.strip() == "your_gemini_api_key_here":
            raise RuntimeError(
                "CRITICAL: GEMINI_API_KEY is not set. "
                "Please configure GEMINI_API_KEY in your Hugging Face Space secrets or environment variables."
            )

        try:
            from google import genai  # type: ignore
            self.client = genai.Client(api_key=self.api_key.strip())
        except Exception as e:
            raise RuntimeError(f"Failed to initialize google-genai client: {e}") from e


    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        """
        Call Gemini API using `google-genai` client.
        Falls back gracefully with helpful diagnostics if key is missing or quota exceeded.
        """
        if not self.client:
            raise RuntimeError(
                "Gemini API client is not initialized. Please verify that GEMINI_API_KEY is properly set in your .env file."
            )

        from google.genai import types  # type: ignore

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction if system_instruction else None,
        )

        max_retries = 3
        total_retry_wait = 0.0
        t_call_start = time.perf_counter()

        print(f"[Gemini] Starting generation with model='{self.model_name}' (max_retries={max_retries})")

        for attempt in range(max_retries):
            t_attempt_start = time.perf_counter()
            print(f"[Gemini Attempt {attempt + 1}/{max_retries}] Sending generate_content request...")
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                t_duration = time.perf_counter() - t_attempt_start

                if response and response.text:
                    t_total_gemini = time.perf_counter() - t_call_start
                    if attempt > 0:
                        print(
                            f"[Gemini Success] Succeeded on attempt {attempt + 1}/{max_retries} in {t_duration:.3f}s. "
                            f"(Total Gemini time: {t_total_gemini:.3f}s, including retry wait: {total_retry_wait:.2f}s)"
                        )
                    else:
                        print(f"[Gemini Success] Succeeded on attempt 1 in {t_duration:.3f}s (model: {self.model_name})")
                    return response.text.strip()
                raise RuntimeError("Empty response received from Gemini API.")

            except Exception as e:
                t_duration = time.perf_counter() - t_attempt_start
                error_msg = str(e)
                is_429 = "RESOURCE_EXHAUSTED" in error_msg or "429" in error_msg

                print(
                    f"[Gemini Failure] Attempt {attempt + 1}/{max_retries} failed after {t_duration:.3f}s. "
                    f"Type: {'429 RateLimit/ResourceExhausted' if is_429 else 'API Exception'}"
                )

                # If rate-limited or quota exceeded, log full error text and wait before retrying
                if is_429 and attempt < max_retries - 1:
                    wait_sec = 2 ** (attempt + 1)
                    # Check if error specifies retryDelay
                    import re
                    match = re.search(r'["\']?retryDelay["\']?:\s*["\']?(\d+)s?["\']?', error_msg, re.IGNORECASE)
                    if match:
                        delay_val = int(match.group(1))
                        wait_sec = max(delay_val + 1, wait_sec)
                        print(f"[Gemini 429 Retry] Extracted retryDelay={delay_val}s from API error response.")

                    print(
                        f"[Gemini 429 Retry] Rate limit exhausted on attempt {attempt + 1}. "
                        f"Sleeping for {wait_sec}s before retry attempt {attempt + 2}...\n"
                        f"--- 429 Error Text Begin ---\n{error_msg}\n--- 429 Error Text End ---"
                    )
                    total_retry_wait += wait_sec
                    t_sleep_start = time.perf_counter()
                    time.sleep(wait_sec)
                    t_sleep_actual = time.perf_counter() - t_sleep_start
                    print(f"[Gemini Retry] Slept {t_sleep_actual:.2f}s. Retrying attempt {attempt + 2}/{max_retries} now...")
                    continue

                # Raise the real exception so caller knows Gemini failed; never fail silently
                print(
                    f"[Gemini Fatal] Attempt {attempt + 1}/{max_retries} failed without retry. "
                    f"Error text: {error_msg}"
                )
                raise RuntimeError(f"Gemini API call failed after {attempt + 1} attempt(s): {error_msg}") from e

        raise RuntimeError(f"Gemini API generation failed after {max_retries} attempt(s).")


class MockLLM(BaseLLM):
    """
    Mock LLM provider useful for offline testing, CI/CD, and viva simulations
    without consuming API quotas.
    """

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        # Simple rule-based mock for testing retrieval flow offline
        lines = prompt.splitlines()
        q_line = [l for l in lines if l.lower().startswith("question:")]
        question = q_line[0] if q_line else "College Information Query"

        # Check if context was passed
        has_context = "Context:" in prompt or "context:" in prompt.lower()
        if has_context:
            return (
                f"Based on the official college records for {question}:\n"
                "The requested details are documented in the admissions & academic catalog. "
                "Admissions are open through the official portal, and applicants must satisfy the minimum criteria.\n"
                "Source: https://top-autonomous-college-in-odisha.gift.edu.in/"
            )
        else:
            return (
                f"As a general response to {question}: College policies, fees, and dates "
                "typically vary by department. Please refer to official announcements."
            )


def get_llm(provider: str = "gemini", **kwargs) -> BaseLLM:
    """
    Factory function to instantiate an LLM provider.
    Swapping to another provider (e.g. OpenAI or Mock) only requires
    changing the `provider` argument.
    """
    provider_lower = provider.lower()
    if provider_lower == "gemini":
        return GeminiLLM(**kwargs)
    elif provider_lower in {"mock", "test"}:
        return MockLLM()
    else:
        raise ValueError(f"Unsupported LLM provider: '{provider}'. Choose 'gemini' or 'mock'.")

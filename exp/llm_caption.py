import atexit
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

PROMPT = (
    "Below are {n} consecutive values of a time series, min-max normalized to [0, 1]:\n"
    "{values}\n"
    "Describe its temporal pattern in one sentence of at most {max_words} words, covering the overall "
    "trend and notable changes at the beginning, middle and end, e.g. \"The time series remains flat "
    "initially, dips sharply in the late middle, and decreases at the end.\" Reply with the sentence only."
)


class TSCaption():
    """Time Series Caption written by an LLM from a prompt, so no caption model has to be trained.

    Works with any OpenAI-compatible chat API (OpenAI, DeepSeek, Qwen, or a local vLLM / Ollama server),
    configured with the OPENAI_BASE_URL and OPENAI_API_KEY environment variables.
    Captions are cached on disk, so each input window is sent to the LLM only once.
    """

    def __init__(self, max_length, data, seq_len, llm='Qwen/Qwen2.5-7B-Instruct', num_workers=32):
        self.max_length = max_length
        self.llm = llm
        self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY', 'EMPTY'), max_retries=5)
        self.pool = ThreadPoolExecutor(max_workers=num_workers)
        self.lock = threading.RLock()

        self.cache_file = '{}{}_{}_caption_cache.json'.format(data, seq_len, llm.replace('/', '_'))
        self.cache = {}
        if os.path.exists(self.cache_file):
            with open(self.cache_file, 'r') as f:
                self.cache = json.load(f)
        self.saved_size = len(self.cache)
        atexit.register(self.save_cache)

    def ask_llm(self, values):
        prompt = PROMPT.format(n=values.count(',') + 1, values=values, max_words=self.max_length)
        response = self.client.chat.completions.create(
            model=self.llm,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0,
            max_tokens=4 * self.max_length,
        )
        caption = (response.choices[0].message.content or '').strip()
        return caption.split('\n')[0].strip().strip('"')

    def generate(self, x):
        """x: [B, L, 1] min-max normalized series -> list of B captions."""
        keys = [', '.join('{:.2f}'.format(v) for v in series) for series in x.reshape(x.size(0), -1).tolist()]
        with self.lock:
            missing = [k for k in dict.fromkeys(keys) if k not in self.cache]
        if missing:
            captions = list(self.pool.map(self.ask_llm, missing))
            with self.lock:
                self.cache.update(zip(missing, captions))
                if len(self.cache) - self.saved_size >= 1000:
                    self.save_cache()
        return [self.cache[k] for k in keys]

    def save_cache(self):
        with self.lock:
            if len(self.cache) == self.saved_size:
                return
            with open(self.cache_file + '.tmp', 'w') as f:
                json.dump(self.cache, f)
            os.replace(self.cache_file + '.tmp', self.cache_file)
            self.saved_size = len(self.cache)

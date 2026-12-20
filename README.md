# DualSG

[![arXiv](https://img.shields.io/badge/arXiv-2507.21830-8bc34a.svg)](https://arxiv.org/abs/2507.21830)
[![License: MIT](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

**[<a href="https://mp.weixin.qq.com/s/3eitZo9SEmZ01QxeXKGhPw">中文解读1</a>]**
**[<a href="https://mp.weixin.qq.com/s/zry87cssdiVhpNmxZdATHg">中文解读2</a>]**
**[<a href="https://mp.weixin.qq.com/s/XxjTpkGfJcJDWP0r19R6-Q">中文解读3</a>]**

This is the official implementation of our paper:  **DualSG: A Dual-Stream Explicit Semantic-Guided Multivariate Time Series Forecasting Framework**

## Updates
- **2026-12**: Many users told us that training the Time Series Caption model is cumbersome and that the trained model is slow at inference. DualSG now writes captions by prompting an LLM directly, so no caption model has to be trained. Any OpenAI-compatible API or locally served LLM works; see [Time Series Caption with an LLM](#time-series-caption-with-an-llm).


<div align="center">
  <img src="./framework.png" alt="DualSG framework" width="850">
</div>

> Multivariate Time Series Forecasting (MTSF) is fundamental to many real-world applications. Recent studies leverage Large Language Models (LLMs) for MTSF, but treating them as end-to-end forecasters often sacrifices numerical precision, while latent-space alignment between text and time series remains challenging. We propose **DualSG**, a dual-stream framework that uses LLMs as **semantic guidance modules** rather than standalone predictors. DualSG introduces **Time Series Caption**, an explicit natural-language summary of temporal patterns, providing interpretable context for LLMs. A caption-guided fusion module further captures inter-variable dependencies with reduced noise and computation. Experiments across diverse datasets show consistent improvements over 15 state-of-the-art methods.


### Distinctive Aspects of Our Approach

Our work departs from existing LLM-based time series forecasting methods by redefining the role of LLMs. Instead of using them as end-to-end predictors or relying on implicit latent-space alignment, we position LLMs as **explicit semantic guides** that refine numerical forecasts. By introducing **Time Series Caption**, we convert temporal patterns into interpretable natural language, enabling effective semantic guidance without sacrificing numerical precision. This design preserves the strengths of traditional forecasting models while incorporating high-level reasoning in a controlled and transparent manner.

<div align="center">
  <img src="./ideas.png" alt="DualSG idea" width="550">
</div>

## Project Structure
```
├── models/ 
├── exp/ # Experiment runners
├── data_provider/ # Dataset loaders
├── layers/ # Transformer components
├── utils/ # Tools, losses, metrics
├── TS_Caption_GPT/ # Time-aware GPT2 decoder and checkpoints
├── scripts/ # Shell scripts for reproducibility
├── run.py # Entry point for numerical forecasting
├── requirements.txt # Python dependencies
└── README.md
```

## Setup

```bash
conda create -n dualsg python=3.9
conda activate dualsg
pip install -r requirements.txt
```
Place your datasets under ./dataset/. See data_provider/ for supported formats.

### Time Series Caption with an LLM
Captions are now written by an LLM from a prompt, so the caption model in `TS_Caption_GPT/` no longer has to be trained. Any OpenAI-compatible API works (OpenAI, DeepSeek, Qwen, or a local vLLM / Ollama server):

```bash
# serve an open LLM locally (in another terminal), or skip this and use a hosted API
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000

export OPENAI_BASE_URL=http://localhost:8000/v1   # base URL of the API
export OPENAI_API_KEY=EMPTY                        # your API key ("EMPTY" for a local server)
```
Choose the model with `--caption_llm` (default `Qwen/Qwen2.5-7B-Instruct`). Captions are cached in `<data><seq_len>_<llm>_caption_cache.json`, so each window is sent to the LLM only once.

# Usage
Long-term Forecasting
```bash
bash DualSG/scripts/DualSG/DualSG_ETTh1.sh
```

# Citation
If you find our work helpful, please consider citing us:

```bibtex
@inproceedings{ding2025dualsg,
  title={DualSG: A Dual-Stream Explicit Semantic-Guided Multivariate Time Series Forecasting Framework},
  author={Ding, Kuiye and Fan, Fanda and Wang, Yao and Jian, Ruijie and Wang, Xiaorui and Gong, Luqi and Jiang, Yishan and Luo, Chunjie and Zhan, Jianfeng},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={508--517},
  year={2025}
}
```
# Acknowledgements

All the experiment datasets are public, and we obtain them from the following links:

- Time-Series-Library: https://github.com/thuml/Time-Series-Library/.

- TFB: https://github.com/decisionintelligence/TFB.

- TimeMixer: https://github.com/kwuking/TimeMixer.

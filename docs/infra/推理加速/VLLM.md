---
title: "VLLM"
order: 3
updated: 2026-04-14
---

## Install

```Bash
conda create -n myenv python=3.12 -y
conda activate myenv
pip install -U vllm --torch-backend=auto

pip install qwen-vl-utils==0.0.14 # for qwenvl 
```

使用指南：https://docs.vllm.com.cn/projects/recipes/en/latest/index.html

## 离线批量推理

```Python
from vllm import LLM, SamplingParams
# LLM 是用于运行 vLLM 引擎离线推理的主类。
# SamplingParams 指定了采样过程的参数

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
# 采样温度0.8，核心采样概率0.95
llm = LLM(model="facebook/opt-125m")
# 默认情况下，vLLM 从 HuggingFace 下载模型。如果您想使用 ModelScope 的模型，
# 请在初始化引擎之前设置环境变量 VLLM_USE_MODELSCOPE
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
```

## OpenAI 兼容服务器

vLLM 可以部署为实现 OpenAI API 协议的服务器，默认在 [http://localhost:8000](http://localhost:8000/)启动，服务器目前 1 次托管 1 个模型，并实现了诸如：列出模型、创建聊天补全和创建补全等端点。

```Python
vllm serve Qwen/Qwen2.5-1.5B-Instruct
# 使用 --host 和 --port 参数指定地址
# 使用 --api-key 或环境变量 VLLM_API_KEY，
# 以启用服务器检查请求头中的 API 密钥

# 列出模型
curl http://localhost:8000/v1/models

# vllm 部署 qwen3 vl
export TRITON_CACHE_DIR=/tmp/triton-cache # 指定triton换成地址，默认~/.triton/cache

# 创建目录（确保路径存在且可写）
# mkdir -p "$VLLM_CACHE_ROOT" "$HF_HOME" "$TRITON_CACHE_DIR"

vllm serve "/cpfs01/qw_workspace/DataTool/checkpoint/Qwen3-VL-235B-A22B-Thinking" \
    --served-model-name Qwen/Qwen3-VL-235B-A22B-Thinking \
    --tensor-parallel-size 8 \
    --mm-encoder-tp-mode data \ 
        # data/tensor 设置处理视觉的方式 
        # data 每个显卡有完整的视觉编码器，并行处理，
        # tensor 视觉编码器权重分到8张卡上，All-Reduce处理
    --enable-expert-parallel \ # MOE专家并行
    --host 0.0.0.0 \
    --port 11452 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 16 \
    --enable-auto-tool-choice \  # 明确允许客户端发送 tool_choice="auto" 请求
    --tool-call-parser qwen \ # 指定 vLLM 如何解析 Qwen 模型的输出以提取工具调用。Qwen 系列模型通常使用 qwen 解析器。
    --distributed-executor-backend mp \
    --media-io-kwargs '{"video": {"num_frames": 500, "fps": 24, "frame_recovery": true}}' \
    --allowed-local-media-path "/cpfs01/qw_workspace"
    #--max-model-len 8192 \
    #--max-num-batched-tokens 9192 \

```

## OpenAI Chat Completion Client For Multimodal：

https://docs.vllm.ai/en/latest/examples/online_serving/openai_chat_completion_client_for_multimodal/?h=openai

FROM python:3.11

ARG http_proxy
ARG https_proxy

RUN pip install  \
    pandas  \
    datasets=="2.19.2"  \
    evaluate  \
    wrapt_timeout_decorator  \
    vllm  \
    "pyarrow<14"  \
    "numpy<2"  \
    scikit-learn  \
    matplotlib  \
    seaborn  \
    rouge_score \
    dynaconf  \
    openai \
    git+https://github.com/toon-format/toon-python.git

WORKDIR /app

RUN git clone https://github.com/TableBench/TableBench.git ; git clone https://github.com/InfiAgent/InfiAgent.git
RUN mkdir -p /app/InfiAgent/data ; wget -O /app/InfiAgent/data/TableBench_DP.jsonl https://huggingface.co/datasets/Multilingual-Multimodal-NLP/TableBench/resolve/main/TableBench_DP.jsonl

RUN mkdir -p /app/result
COPY ./dabench_result.jsonl ./tabench_result.jsonl /app/result/
COPY ./eval_dabench.sh ./eval_tabench.sh ./settings.yaml ./datakit.py ./tabench.py ./dabench.py /app/
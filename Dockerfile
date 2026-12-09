FROM python:3.12-slim
RUN python -m pip install --no-cache-dir 'sglang-pq-fhe[demo] @ https://github.com/Rupam-M/sglang_pq_fhe/releases/download/v0.1.0a0/sglang_pq_fhe-0.1.0a0-py3-none-linux_x86_64.whl#sha256=8059561c92191493400c43c2f74378d3a3c19b4ae34b1fe8284abfcce70be533'
ENTRYPOINT ["sglang-pq-fhe-demo"]
CMD ["Hello", "--json"]

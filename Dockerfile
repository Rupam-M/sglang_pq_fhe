FROM python:3.12-slim
RUN python -m pip install --no-cache-dir 'sglang-pq-fhe[demo] @ https://github.com/Rupam-M/sglang_pq_fhe/releases/download/v0.2.0a0/sglang_pq_fhe-0.2.0a0-py3-none-linux_x86_64.whl#sha256=ed3a9dd4b5456a122c51f02d57b2baa0d2da0ec9d880a96129613241965fdd65'
ENTRYPOINT ["sglang-pq-fhe-demo"]
CMD ["Hello", "--json"]

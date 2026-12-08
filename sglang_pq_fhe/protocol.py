"""Fixed geometry and capabilities for the measured v1 model artifact."""
MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
PROTOCOL = "open-ai-fhe.greedy-table.v1"
ROWS = 49152
STEPS = 3
REQUEST_BYTES = 24
RESPONSE_BYTES = STEPS * 4 * 2049 * 8
EVALUATION_BYTES = (769 * 2 * 4 * 2048 + 2 * 2049 * 2 * 2 * 2048 + 2048 * 2 * 770) * 8

# Flash Decoding

Run these commands from the repository root with TileLang and PyTorch installed
for your GPU. Install `einops` for the grouped-query example and `pytest` for
the tests:

```bash
python -m pip install einops pytest
```

- [Grouped-query decoding](example_gqa_decode.py) runs a single query token per
  sequence with a fixed KV length. It compares the output with a PyTorch
  reference and reports latency. Use `--tune` to search kernel configurations.
- [Multi-head attention inference](example_mha_inference.py) uses multiple query
  tokens, checks the result against PyTorch, and reports latency and throughput.
- [Variable-length GQA with attention pooling](example_gqa_decode_varlen_logits.py)
  includes a benchmark and a PyTorch check for the output and pooled logits.
  The script entry point runs the benchmark. The PyTorch check runs through
  pytest.

```bash
python examples/flash_decoding/example_gqa_decode.py
python examples/flash_decoding/example_mha_inference.py
python -m pytest examples/flash_decoding/test_example_flash_decoding.py
```

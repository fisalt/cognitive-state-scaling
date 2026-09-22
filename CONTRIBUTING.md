# Contributing

This is an experiment-first research repository.

1. Open an issue describing the equation, state layout, and expected complexity.
2. Add or update a readable PyTorch reference before adding an optimized kernel.
3. Test forward output, input gradients, parameter gradients, initial-state gradients,
   non-contiguous inputs, odd dimensions, and streaming state carry.
4. Benchmark only after warm-up and report hardware, software versions, shapes, dtype,
   sequence length, and both median and tail latency.
5. Do not commit checkpoints, datasets, credentials, unpublished manuscripts, or absolute
   machine paths.

Formatting and tests:

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest
```

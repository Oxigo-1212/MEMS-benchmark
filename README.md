# MEMS-benchmark

Run the five numerical methods on a MEMS dataset with Python 3.14.

```sh
python main.py datasets/example.txt
python -m unittest discover
```

Running `python main.py` uses the bundled example. The output reports each
case's convergence status, estimate, residual, and evaluation counts.

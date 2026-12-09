"""TileLang-specific runtime overrides.

Legacy TVMScript parser and Buffer overrides were removed after rebasing onto
external ``apache/tvm-tirx``, where the eager AST builder drives all parsing
and ``TensorVar`` indexing validates dimensionality natively.
"""

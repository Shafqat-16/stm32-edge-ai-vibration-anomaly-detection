"""Signal simulation, DSP, and feature-extraction reference pipeline.

This package is the Python reference implementation of the same
data-processing pipeline that runs on the embedded target (see
``firmware/``). Keeping both implementations in the same repository,
operating on the same window size and feature definitions, is what lets
the ML pipeline in ``ml/`` train a model that is valid for the C
inference engine that will consume its exported weights.
"""

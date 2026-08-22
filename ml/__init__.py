"""Model training, evaluation, and embedded export pipeline.

Depends on ``simulation`` for shared configuration (class labels, feature
names) and for the dataset format produced by
``simulation.generate_dataset``. Nothing in ``simulation`` depends on
``ml``, so the DSP/feature reference implementation stays usable on its
own (e.g. by firmware engineers who never need to touch model training).
"""

# Third-Party Notices

## Prime-RL v0.12.0 Muon Coefficients (Optional Backend)

The optional `prime_muon_v012` optimizer backend in `src/mlpt/optimizers.py`
reproduces the single-device quintic Newton-Schulz polynomial schedule and
unnormalized Nesterov momentum convention from:

- Repository: `https://github.com/PrimeIntellect-ai/prime-rl`
- Commit: `0c846e03b025a65b3c9a62a439f547a48ecc938a`
- File: `src/prime_rl/trainer/optim/muon.py`
- License: Apache License 2.0

This implementation excludes distributed bucketing/QuACK kernels and is kept
explicitly separate from the default `adamw` CPU reference optimizer. It is
never silently substituted for or relabeled as another optimizer.

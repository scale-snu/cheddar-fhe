# Changelog

## 1.1.0

### Added

- StC-first (slim) bootstrapping with a full-slot 32-bit preset at scale 2^35.
- Optional CUDA Graph capture and replay for GPU operations.
- Configurable EvalMod settings and coefficients in bootstrapping parameter JSON,
  including a 32-bit preset for sparse secrets with Hamming weight 64.
- Python tools for generating 32-bit CtS-first parameters and estimating the
  probability of exceeding the EvalMod range.
- Native CUDA builds for Blackwell GPUs with compute capability 12.0.

### Changed

- Extend BSGS fusion to combine baby-step key multiplication and automorphisms
  with giant-step plaintext multiplication and accumulation in one kernel.
- Compress hoisted plaintext weights to reduce GPU memory traffic.
- Process ModUp digits and paired ModDown-and-rescale operations in parallel.
- Skip intermediate basis-conversion reductions when the parameter bounds
  permit it.
- Use GMP by default for high-precision arithmetic.
- Switch the test utilities to a cryptographically secure random number
  generator based on ChaCha20.

### Upgrading

- Rebuild applications that link against Cheddar. The `BootParameter`
  constructor and object layout changed to support StC-first bootstrapping.
- Regenerate custom CtS-first bootstrapping JSON with
  `tools/generate_parameters.py` or add the matching `mod_coefficients` array.

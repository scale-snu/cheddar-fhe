# Parameter generation

Requires Python 3 and NumPy. Run from the repository root:

```bash
python3 tools/generate_parameters.py --output parameters/custom.json
```

Defaults: N=2^16, scale=2^35, sparse h=32, degree-30 discrete EvalMod with
three double angles (8 levels), CtS=4, StC=3, and dnum=4. Without `--output`,
the complete JSON is printed to stdout. Primes and coefficients are generated
together; the EvalMod level count is derived from the actual coefficients.

For scale=2^40:

```bash
python3 tools/generate_parameters.py \
  --log-scale 40 --normal-level 16 --output parameters/custom_40.json
```

`--normal-level` is the StC input level; the boot output level is this minus
`--stc-level`. `--evalmod-log-scale` selects the target bit size of EvalMod
rescale-prime products. The runtime derives its starting scale from those
primes; there is no separate JSON override.

```bash
bash tools/generate_parameters_example.sh
```

This generates scale 30/35/40 and an explicit h=64 example in
`build/generated-parameters/`. An optional first argument changes that directory.

## EvalMod coefficients

`detail/evalmod_coeffs.py` produces Chebyshev coefficients, with the normalization
`K = initial_K * 2^num_double_angle` and input `x = (I + m - 1/4) / K`.

- `discrete`: Han-Ki interpolation around integer centers `|I| < K`.
  Raising `--max-rounding-int` does not extend its interpolation nodes; use
  continuous fitting for a wider range.
- `continuous`: even least-squares fitting on the full interval `[-D,D]`.
  Its Chebyshev weight is unrelated to the probability distribution of I.
  Unless specified explicitly, `D = (max_rounding_int + 1/4 + 2^-ratio) / K`.

For an h=32 candidate covering integers through 16, still using 8 levels:

```bash
python3 tools/generate_parameters.py --method continuous \
  --max-rounding-int 16 --output parameters/continuous_32.json
```

The low-level tool can also replace coefficients in an existing JSON:

```bash
python3 tools/detail/evalmod_coeffs.py continuous \
  --parameter-json parameters/bootparam_40_h64.json \
  --max-rounding-int 28 --format json > parameters/refit_64.json
python3 tools/detail/evalmod_coeffs.py check \
  --parameter-json parameters/refit_64.json
```

`evalmod_approximation` records the generation method, degree and requested
range. Derived domain values are omitted; only a custom domain differing from
the formula above is recorded for reproduction.
The runtime uses the coefficients, not this metadata. Reported error
bits are `-log2(max sampled error)` against the sine target after double angles.
They are not encrypted Boot precision. `check` only checks coefficient
reproduction; neither command certifies approximation accuracy or failure rate.
Changing degree or double angles may require a new prime chain; use the wrapper.

## Irwin-Hall range-overflow probability

```bash
python3 tools/detail/irwin_hall.py \
  --hamming-weight 64 --max-rounding-int 27 --target-bits 128
```

Let `L = max_rounding_int`. The reported probability concerns **one Boot where
at least one of N coefficient carry variables lies outside the chosen range**.
The two models are separate:

- `guidelines`: `X` is the sum of `h+1` independent `U(-1/2,1/2)` variables;
  the per-coefficient event is `|X| > L` ([Appendix A](https://cic.iacr.org/p/1/4/26/pdf)).
- `rounded-carry`: `I = round(S-m)`, with `S` the sum of `h` such variables and
  the assumption `|m| <= eta = 2^-log_message_ratio`, including input noise.
  `Pr(|I| > L)` is bounded by `Pr(|S| > L+1/2-eta)`.

For a per-coefficient bound `p`, the whole-Boot union bound is `min(1,N*p)`;
it does not assume independence between coefficients. All values are reported
as `-log2(probability bound)`: larger is better, and 128 means at most 2^-128.
The target and minimum range apply to this **range-overflow bound only**.
Approximation errors inside the range, CKKS evaluation noise and failures of
the desired final precision are not included. The uniform-distribution model
and the rounded-carry message/noise bound are assumptions, not runtime checks.

#!/usr/bin/env python3
"""Generate the EvalMod polynomial coefficients used by BootParameter.

EvalMod adds -0.25/actual_K to its input, evaluates one polynomial p(x) in the
Chebyshev basis on [-1, 1], then applies num_double_angle steps of
y <- 2*y^2 - c. With actual_K = 2^num_double_angle * initial_K, the result is
(1/2pi) * sin(2pi * actual_K * t) when

    p(x) ~= (0.5/pi)^(1/2^num_double_angle) * cos(2pi * initial_K * x).

p only has to be accurate where its input lands: x = (I + m - 0.25)/actual_K,
where I is the rounding integer of the bootstrap mod-up and
|m| <= 2^-log_message_ratio. The range of I grows with the Hamming weight of
the bootstrap secret.

Methods:

  discrete    Han-Ki interpolation (Han and Ki, "Better Bootstrapping for
              Approximate Homomorphic Encryption", ePrint 2019/688), as in
              Lattigo's CosDiscrete (utils/cosine/cosine_approx.go). Nodes sit
              within 2^-log_message_ratio of every integer |I| < actual_K, so
              it needs at least 2*actual_K - 1 coefficients.
  continuous  Even least-squares fit with Chebyshev weight on |x| <= D. This is
              Lattigo's CosContinuous restricted to the inputs that occur, and
              avoids the minimum degree imposed by discrete interpolation.


The presets in parameters/bootparam_*.json are reproduced by:

  python3 tools/detail/evalmod_coeffs.py discrete --num-double-angle 3 --degree 30
  python3 tools/detail/evalmod_coeffs.py continuous --num-double-angle 4 --degree 31 \\
      --max-rounding-int 27

`python3 tools/detail/evalmod_coeffs.py check` regenerates the JSON presets and compares
their polynomial values. Generate a complete replacement JSON with:

  python3 tools/detail/evalmod_coeffs.py continuous \\
      --parameter-json parameters/bootparam_40_h64.json \\
      --format json > /tmp/bootparam.json

Secret Hamming weights are preserved; the script does not derive a failure
probability or security level from them.
"""

import argparse
import decimal
import json
import math
import pathlib
import sys
from decimal import Decimal as Dec

import numpy as np
from numpy.polynomial import chebyshev as cheb

INITIAL_K = 2
LOG_MESSAGE_RATIO = 5  # BootParameter default
UNSUPPORTED_BOOT_FIELDS = (
    "subring_log_degree", "subring_hamming_weight", "intermediate_modraise",
    "intermediate_num_aux", "intermediate_rescale_aux",
    "evalmod_log_scale",
)


def actual_k(num_double_angle, initial_k=INITIAL_K):
    return (1 << num_double_angle) * initial_k


def scale_factor(num_double_angle):
    return (0.5 / np.pi) ** (1.0 / 2 ** num_double_angle)


def target(x, num_double_angle, initial_k=INITIAL_K):
    return scale_factor(num_double_angle) * np.cos(2 * np.pi * initial_k * x)


def han_ki_degrees(degree, K, dev):
    """Number of nodes per integer interval (Lattigo genDegrees)."""
    log2 = np.log2
    log2_two_pi = log2(2 * np.pi)
    err = 1.0 / dev
    totdeg = 2 * K - 1
    deg = [1] * K
    base = -sum(log2(i) for i in range(1, 2 * K))
    base += (2 * K - 1) * log2_two_pi + log2(err)
    bdd = [base + sum(log2(j + err) for j in range(1, K - i))
           + sum(log2(j + err) for j in range(1, K + i)) for i in range(K)]
    while totdeg < degree + 1:
        if totdeg >= degree + 1:
            break
        maxi = int(np.argmax(bdd))
        if maxi != 0:
            if totdeg + 2 > degree + 1:
                break
            for i in range(K):
                bdd[i] += 2 * log2_two_pi - log2(totdeg + 1) - log2(totdeg + 2)
                if i != maxi:
                    bdd[i] += log2(abs(i - maxi) + err) + log2(i + maxi + err)
                else:
                    bdd[i] += log2(err) - 1.0 + log2(2.0 * i + err)
            totdeg += 2
        else:
            bdd[0] += log2(err) - 1.0 + log2_two_pi - log2(totdeg + 1)
            for i in range(1, K):
                bdd[i] += log2_two_pi + log2(i + err) - log2(totdeg + 1)
            totdeg += 1
        deg[maxi] += 1
    return deg, totdeg


def fit_discrete(num_double_angle, degree, log_message_ratio, initial_k=INITIAL_K):
    """Han-Ki interpolation, matching Lattigo's CosDiscrete output.

    The nodes cluster around each integer, so the interpolation system is
    ill-conditioned. It is solved in 80-digit decimal arithmetic (Lattigo uses
    256-bit floats) and rounded to float64 at the end.
    """
    K = actual_k(num_double_angle, initial_k)
    if degree < 2 * K - 2:
        raise ValueError(f"discrete: actual_K = {K} needs degree >= {2*K-2}; "
                         "use the continuous method for a smaller degree")
    deg, totdeg = han_ki_degrees(degree, K, float(1 << log_message_ratio))
    if totdeg - 1 > degree:
        raise ValueError(f"discrete: actual_K = {K} needs degree >= {totdeg-1}")
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        pi = _dec_pi()
        nodes = [Dec(0)] if deg[0] % 2 else []
        for i in range(K - 1, -1, -1):
            for j in range(deg[i] // 2 if i == 0 else deg[i]):
                d = _dec_cos(pi * j / deg[i], pi) / (1 << log_message_ratio)
                nodes += [i + d, -(i + d)]
        x = [(n - Dec("0.25")) / K for n in nodes]
        scale = Dec(scale_factor(num_double_angle))
        y = [scale * _dec_cos(2 * pi * initial_k * xi, pi) for xi in x]
        rows = []
        for xi in x:
            row = [Dec(1), xi]
            while len(row) < totdeg:
                row.append(2 * xi * row[-1] - row[-2])
            rows.append(row[:totdeg])
        coeffs = np.array([float(c) for c in _dec_solve(rows, y)])
    coeffs[1::2] = 0.0  # EvalMod evaluates an even polynomial
    return coeffs


def _dec_pi():
    """pi by the Gauss-Legendre iteration."""
    a, b, t, p = Dec(1), Dec(1) / Dec(2).sqrt(), Dec(1) / 4, Dec(1)
    for _ in range(max(10, decimal.getcontext().prec.bit_length() + 1)):
        a, b, t, p = ((a + b) / 2, (a * b).sqrt(),
                      t - p * ((a - b) / 2) ** 2, 2 * p)
    return (a + b) ** 2 / (4 * t)


def _dec_cos(x, pi):
    x %= 2 * pi
    eps = Dec(10) ** -(decimal.getcontext().prec + 2)
    term, total, n = Dec(1), Dec(1), 0
    while abs(term) > eps:
        n += 2
        term = -term * x * x / (n * (n - 1))
        total += term
    return total


def _dec_solve(a, b):
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    a = [row[:] + [bi] for row, bi in zip(a, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            for k in range(c, n + 1):
                a[r][k] -= f * a[c][k]
    x = [Dec(0)] * n
    for r in range(n - 1, -1, -1):
        s = sum(a[r][k] * x[k] for k in range(r + 1, n))
        x[r] = (a[r][n] - s) / a[r][r]
    return x


def fit_continuous(num_double_angle, degree, domain, samples=20001,
                   initial_k=INITIAL_K):
    """Even weighted least squares, with a high-precision basis conversion.

    Keep the original uniform grid and regularized Chebyshev weight. A float64
    fit followed by evaluation outside [-D,D] amplifies tiny high-degree noise
    when D is small, producing large coefficients and poor CKKS precision.
    Moments and T_i*T_j = (T_(i+j)+T_|i-j|)/2 form the small normal system in
    decimal arithmetic; polynomial composition uses the same precision.
    """
    if samples < 3 or samples % 2 == 0:
        raise ValueError('continuous fitting needs an odd sample count >= 3')
    with decimal.localcontext() as ctx:
        conversion_digits = degree * max(0.0, math.log10(2) - math.log10(domain))
        ctx.prec = max(80, 40 + math.ceil(conversion_digits))
        D = Dec(str(domain))
        pi = _dec_pi()
        scale = Dec(scale_factor(num_double_angle))
        frequency = 2 * pi * initial_k * D
        size = degree // 2 + 1
        moments = [Dec(0)] * (2 * size - 1)
        rhs = [Dec(0)] * size
        # Even target and basis: pair the positive/negative grid points.
        for j in range((samples + 1) // 2):
            x = 2 * Dec(j) / (samples - 1) - 1
            weight = (1 if x == 0 else 2) / (1 - x*x + Dec("1e-9")).sqrt()
            y = scale * _dec_cos(frequency * x, pi)
            t2 = 2*x*x - 1
            prev, cur = Dec(1), t2
            for n in range(2 * size - 1):
                if n == 0:
                    t = Dec(1)
                elif n == 1:
                    t = t2
                else:
                    prev, cur = cur, 2*t2*cur - prev
                    t = cur
                moments[n] += weight * t
                if n < size:
                    rhs[n] += weight * y * t
        rows = [[(moments[i+j] + moments[abs(i-j)]) / 2
                 for j in range(size)] for i in range(size)]
        even = _dec_solve(rows, rhs)
        return _dec_global_coefficients(even, degree, D)


def _dec_global_coefficients(even, degree, domain):
    """Compose sum c_n T_n(x/domain) in T_n(x), at caller's precision."""
    c = [even[n // 2] if n % 2 == 0 else Dec(0) for n in range(degree + 1)]
    inv = 1 / domain
    prev = [Dec(1)] + [Dec(0)] * degree
    cur = [Dec(0), inv] + [Dec(0)] * (degree - 1)
    result = [c[0] * t for t in prev]
    # x*T_0=T_1, x*T_j=(T_(j-1)+T_(j+1))/2 for j>0.
    for n in range(2, degree + 1):
        nxt = [Dec(0)] * (degree + 1)
        nxt[1] += 2 * inv * cur[0]
        for j in range(1, degree + 1):
            nxt[j-1] += inv * cur[j]
            if j < degree:
                nxt[j+1] += inv * cur[j]
        nxt = [a-b for a, b in zip(nxt, prev)]
        result = [a+c[n]*b for a, b in zip(result, nxt)]
        prev, cur = cur, nxt
    return np.array([float(value) for value in result])


def chain_error(coeffs, num_double_angle, log_message_ratio, max_rounding_int,
                initial_k=INITIAL_K):
    """Sampled max error against sin(2pi*m)/2pi, including double angles."""
    K = actual_k(num_double_angle, initial_k)
    m = np.linspace(-1.0, 1.0, 257) * 2.0 ** -log_message_ratio
    rounding = np.arange(-max_rounding_int, max_rounding_int + 1)
    t = ((rounding[:, None] + m[None, :]) / K).ravel()
    y = cheb.chebval(t - 0.25 / K, coeffs)
    c = scale_factor(num_double_angle)
    for _ in range(num_double_angle):
        c *= c
        y = 2 * y * y - c
    expected = np.broadcast_to(np.sin(2 * np.pi * m) / (2 * np.pi),
                               (len(rounding), len(m))).ravel()
    return np.max(np.abs(y - expected))


def generate(method, num_double_angle, degree, log_message_ratio, domain,
             initial_k=INITIAL_K):
    if method == "discrete":
        return fit_discrete(num_double_angle, degree, log_message_ratio, initial_k)
    if method == "continuous":
        return fit_continuous(num_double_angle, degree, domain, initial_k=initial_k)
    raise ValueError(f"unsupported approximation method: {method}")


def read_parameters(path):
    data = json.loads(pathlib.Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("parameter JSON must be an object")
    unsupported = [key for key in UNSUPPORTED_BOOT_FIELDS if key in data]
    if unsupported:
        raise ValueError(f"unsupported boot fields: {', '.join(unsupported)}")
    return data


def approximation_settings(method, rounds, degree, ratio, initial_k,
                           imax=None, domain=None):
    if method not in ("discrete", "continuous"):
        raise ValueError(f"unsupported approximation method: {method}")
    for name, value, low, high in [
        ("num_double_angle", rounds, 0, 30),
        ("initial_K", initial_k, 1, 2**31 - 1),
        ("log_message_ratio", ratio, 0, 62),
        ("degree", degree, 2, 2**31 - 1),
    ]:
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    K = actual_k(rounds, initial_k)
    if K > 2**31 - 1:
        raise ValueError("initial_K * 2^num_double_angle exceeds the int range")
    imax = K - 1 if imax is None else imax
    if type(imax) is not int or not 0 <= imax <= 2**31 - 1:
        raise ValueError("max_rounding_int must be a nonnegative int32 integer")
    if method == "discrete":
        if domain is not None:
            raise ValueError("--domain applies only to continuous fitting")
        if imax >= K:
            raise ValueError(f"discrete nodes cover |I| < {K}; increasing "
                             "--max-rounding-int does not extend the fit; "
                             "use continuous fitting for a wider range")
        if degree < 2*K - 2:
            raise ValueError(f"discrete actual_K={K} needs degree >= {2*K-2}")
    else:
        needed = (imax + 0.25 + 2.0**-ratio) / K
        domain = needed if domain is None else domain
        if (type(domain) not in (int, float) or not math.isfinite(domain)
                or domain < needed):
            raise ValueError(f"continuous domain must cover the full requested "
                             f"input range: domain >= {needed}")
    return imax, domain


def check(path):
    """Check coefficient reproduction, not approximation accuracy or Boot DFR."""
    path = pathlib.Path(path)
    paths = sorted(path.glob("bootparam_*.json")) if path.is_dir() else [path]
    if not paths:
        print(f"No boot parameter JSON files in {path}", file=sys.stderr)
        return False
    ok = True
    for source in paths:
        try:
            data = read_parameters(source)
            preset = data["evalmod_approximation"]
            k = data.get("num_double_angle", 3)
            ratio = data.get("log_message_ratio", LOG_MESSAGE_RATIO)
            initial_k = data.get("initial_K", INITIAL_K)
            _, domain = approximation_settings(
                preset["method"], k, preset["degree"], ratio, initial_k,
                preset.get("max_rounding_int"), preset.get("domain"))
            values = data["mod_coefficients"]
            if (not isinstance(values, list) or len(values) < 3
                    or any(type(c) not in (int, float) or not math.isfinite(c)
                           for c in values)):
                raise ValueError("mod_coefficients must be a finite numeric array")
            ref = np.trim_zeros(np.array(values, dtype=float), trim="b")
            got = np.trim_zeros(generate(preset["method"], k, preset["degree"],
                                        ratio, domain, initial_k), trim="b")
            if len(ref) < 3 or len(got) != len(ref):
                raise ValueError("coefficient degree does not match fitting metadata")
            D = 1.0 if domain is None else domain
            xs = np.linspace(-D, D, 100001)
            value_diff = np.max(np.abs(cheb.chebval(xs, got)
                                       - cheb.chebval(xs, ref)))
            good = math.isfinite(value_diff) and value_diff < 1e-13
            ok &= good
            bits = math.inf if value_diff == 0 else -math.log2(value_diff)
            print(f"{source.name}: coefficient reproduction "
                  f"-log2(max value difference)={bits:.2f}: "
                  f"{'OK' if good else 'MISMATCH'}")
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
            print(f"{source.name}: INVALID: {error}", file=sys.stderr)
            ok = False
    return ok


def main():
    p = argparse.ArgumentParser(
        description="Generate EvalMod coefficients for BootParameter.")
    p.add_argument("method", choices=["discrete", "continuous", "check"])
    p.add_argument("--num-double-angle", type=int)
    p.add_argument("--initial-k", type=int)
    p.add_argument("--degree", type=int)
    p.add_argument("--log-message-ratio", type=int)
    p.add_argument("--max-rounding-int", type=int,
                   help="largest |I| to support (default actual_K - 1)")
    p.add_argument("--domain", type=float,
                   help="continuous: fit on |x| <= DOMAIN (default: the "
                        "smallest domain that covers --max-rounding-int)")
    p.add_argument("--parameter-json", type=pathlib.Path,
                   help="read parameters and fitting metadata from this JSON")
    p.add_argument("--parameters-dir", type=pathlib.Path,
                   default=pathlib.Path(__file__).resolve().parents[2] / "parameters")
    p.add_argument("--format", choices=["cpp", "json"], default="cpp")
    a = p.parse_args()

    if a.method == "check":
        sys.exit(0 if check(a.parameter_json or a.parameters_dir) else 1)
    try:
        data = read_parameters(a.parameter_json) if a.parameter_json else {}
    except (OSError, ValueError) as error:
        p.error(str(error))
    use_stored_domain = all(value is None for value in (
        a.max_rounding_int, a.num_double_angle, a.initial_k, a.log_message_ratio))
    preset = data.get("evalmod_approximation", {})
    if not isinstance(preset, dict):
        p.error("evalmod_approximation must be an object")
    if a.num_double_angle is None:
        a.num_double_angle = data.get("num_double_angle")
    if a.degree is None:
        a.degree = preset.get("degree")
    if a.initial_k is None:
        a.initial_k = data.get("initial_K", INITIAL_K)
    if a.log_message_ratio is None:
        a.log_message_ratio = data.get("log_message_ratio", LOG_MESSAGE_RATIO)
    if a.num_double_angle is None or a.degree is None:
        p.error("--num-double-angle and --degree are required")
    imax = (preset.get("max_rounding_int")
            if a.max_rounding_int is None else a.max_rounding_int)
    domain = a.domain
    if domain is None and use_stored_domain and preset.get("method") == a.method:
        domain = preset.get("domain")
    try:
        imax, domain = approximation_settings(
            a.method, a.num_double_angle, a.degree, a.log_message_ratio,
            a.initial_k, imax, domain)
        coeffs = generate(a.method, a.num_double_angle, a.degree,
                          a.log_message_ratio, domain, a.initial_k)
    except (ValueError, TypeError, ArithmeticError) as error:
        p.error(str(error))
    if not np.all(np.isfinite(coeffs)):
        p.error("fitting produced non-finite coefficients")
    # Only exact trailing zeros are removed by EvalPoly.
    effective = np.trim_zeros(coeffs, trim="b")
    if len(effective) < 3:
        p.error("polynomial has degree less than 2 after trailing-zero trimming")
    levels = (len(effective) - 1).bit_length() + a.num_double_angle
    if "level_config" in data:
        config = data["level_config"]
        if (not isinstance(config, list) or not config
                or any(not isinstance(pair, list) or len(pair) != 2
                       or any(type(n) is not int or n < 0 for n in pair)
                       for pair in config)):
            p.error("level_config must be a nonempty array of integer pairs")
        cts = data.get("num_cts_levels")
        stc = data.get("num_stc_levels")
        if type(cts) is not int or type(stc) is not int or min(cts, stc) < 2:
            p.error("full JSON needs integer num_cts_levels and num_stc_levels >= 2")
        required_level = len(config) - 1 - cts - levels
        if required_level < stc:
            p.error("not enough levels for CtS, EvalMod and StC")
        if (type(data.get("default_encryption_level")) is not int
                or data["default_encryption_level"] != required_level):
            p.error(f"set default_encryption_level to {required_level} for this polynomial "
                    "and num_double_angle before generating a full JSON")
    err = chain_error(coeffs, a.num_double_angle, a.log_message_ratio, imax, a.initial_k)
    error_bits = math.inf if err == 0 else -math.log2(err)
    print(f"EvalPoly degree {len(effective) - 1}, EvalMod levels {levels}; "
          f"sampled sine-target error -log2(max error)={error_bits:.2f} bits "
          f"for |I| <= {imax} (float64); not an encrypted Boot measurement",
          file=sys.stderr)
    if a.format == "json":
        fitting = dict(method=a.method, degree=a.degree, max_rounding_int=imax)
        if a.method == "continuous":
            default_domain = ((imax + 0.25 + 2.0**-a.log_message_ratio)
                              / actual_k(a.num_double_angle, a.initial_k))
            if domain != default_domain:
                fitting["domain"] = domain
        data.update(num_double_angle=a.num_double_angle, initial_K=a.initial_k,
                    log_message_ratio=a.log_message_ratio,
                    mod_coefficients=coeffs.tolist(), evalmod_approximation=fitting)
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print("{")
        for i in range(0, len(coeffs), 2):
            pair = ", ".join(f"{v:.20g}" for v in coeffs[i:i + 2])
            print(f"    {pair}{',' if i + 2 < len(coeffs) else ''}")
        print("}")
        print(f"// Sampled sine-target error: {error_bits:.2f} bits (-log2 max error)")


if __name__ == "__main__":
    main()

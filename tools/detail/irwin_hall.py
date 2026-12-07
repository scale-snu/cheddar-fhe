#!/usr/bin/env python3
"""Compute CKKS carry-range tails using exact Irwin-Hall CDFs.

guidelines: sum of h+1 centered uniforms, threshold L (Appendix A of
https://cic.iacr.org/p/1/4/26/pdf).
rounded-carry: I=round(S-m), S a sum of h centered uniforms, |m|<=eta.
The event |I|>L is contained in |S|>L+1/2-eta.

These are continuous uniform models. N times the two-sided tail is a union
bound; independence between output coefficients is not required. The CDF is
evaluated with exact integers/rationals; only the reported logarithms round.
"""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math


def irwin_hall_cdf(terms, x):
    """P(sum U[0,1] <= x), computed exactly for rational x."""
    if terms < 1:
        raise ValueError('terms must be positive')
    x = Fraction(x)
    if x <= 0:
        return Fraction(0)
    if x >= terms:
        return Fraction(1)
    if x > Fraction(terms, 2):
        return 1 - irwin_hall_cdf(terms, terms - x)
    numerator, denominator = x.numerator, x.denominator
    total = sum((-1)**k * math.comb(terms, k)
                * (numerator - k * denominator)**terms
                for k in range(numerator // denominator + 1))
    return Fraction(total, math.factorial(terms) * denominator**terms)


def centered_tail(terms, threshold):
    """P(|sum U[-1/2,1/2]| > threshold)."""
    if terms < 1:
        raise ValueError('terms must be positive')
    threshold = Fraction(threshold)
    if threshold <= 0:
        return Fraction(1)
    return 2 * irwin_hall_cdf(terms, Fraction(terms, 2) - threshold)


def range_tail(hamming_weight, limit, model, message_bound=Fraction(1, 32)):
    """Per-coefficient range-overflow probability/bound for the chosen model."""
    if hamming_weight < 1 or limit < 0 or message_bound < 0:
        raise ValueError('require h > 0, limit >= 0 and message_bound >= 0')
    if model == 'guidelines':
        return centered_tail(hamming_weight + 1, limit)
    if model == 'rounded-carry':
        threshold = Fraction(limit) + Fraction(1, 2) - message_bound
        return centered_tail(hamming_weight, threshold)
    raise ValueError(f'unsupported model: {model}')


def minimum_range(hamming_weight, coefficient_count, target_bits, model,
                  message_bound=Fraction(1, 32)):
    """Smallest integer L whose union bound is at most 2^-target_bits."""
    if coefficient_count < 1 or target_bits < 1:
        raise ValueError('coefficient count and target bits must be positive')
    target = Fraction(1, 1 << target_bits)
    low, high = 0, hamming_weight + 1 + math.ceil(message_bound)
    while low < high:
        mid = (low + high) // 2
        if coefficient_count * range_tail(
                hamming_weight, mid, model, message_bound) <= target:
            high = mid
        else:
            low = mid + 1
    return low


def probability_bits(probability):
    """Return -log2(p); None denotes a zero probability."""
    if probability == 0:
        return None
    with localcontext() as context:
        context.prec = 80
        p = Decimal(probability.numerator) / Decimal(probability.denominator)
        return float(-p.ln() / Decimal(2).ln())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hamming-weight', type=int, default=64)
    parser.add_argument('--log-degree', type=int, default=16,
                        help='N=2^log-degree coefficients per Boot (default: 16)')
    parser.add_argument('--max-rounding-int', type=int, default=27)
    parser.add_argument('--target-bits', type=int, default=128,
                        help='target range-overflow bound per Boot: 2^-bits')
    parser.add_argument('--log-message-ratio', type=int, default=5,
                        help='rounded-carry model assumes |m| <= 2^-ratio')
    parser.add_argument('--model', choices=['guidelines', 'rounded-carry', 'both'],
                        default='both')
    parser.add_argument('--format', choices=['text', 'json'], default='text')
    args = parser.parse_args()
    if args.hamming_weight < 1 or args.target_bits < 1:
        parser.error('hamming weight and target bits must be positive')
    if not 1 <= args.log_degree <= 30:
        parser.error('log-degree must be in [1, 30]')
    if args.max_rounding_int < 0 or not 0 <= args.log_message_ratio <= 62:
        parser.error('require max-rounding-int >= 0 and message ratio in [0, 62]')
    count = 1 << args.log_degree
    if args.hamming_weight > count:
        parser.error('hamming weight cannot exceed the ring dimension')
    eta = Fraction(1, 1 << args.log_message_ratio)
    models = (['guidelines', 'rounded-carry'] if args.model == 'both'
              else [args.model])
    rows = []
    for model in models:
        tail = range_tail(args.hamming_weight, args.max_rounding_int, model, eta)
        bound = min(Fraction(1), count * tail)
        rows.append({
            'model': model,
            'coefficient_event': ('|sum of h+1 centered uniforms| > L'
                                  if model == 'guidelines' else
                                  '|round(S-m)| > L, |m| <= eta; bounded by '
                                  'Pr(|S| > L+1/2-eta), S=sum of h uniforms'),
            'per_coefficient_overflow_bound_bits': probability_bits(tail),
            'boot_overflow_union_bound_bits': probability_bits(bound),
            'meets_range_target': bound <= Fraction(1, 1 << args.target_bits),
            'minimum_max_rounding_int': minimum_range(
                args.hamming_weight, count, args.target_bits, model, eta),
        })
    result = dict(hamming_weight=args.hamming_weight, coefficient_count=count,
                  max_rounding_int=args.max_rounding_int,
                  target_bits=args.target_bits, message_bound=str(eta),
                  boot_event='at least one of N coefficients exceeds the '
                             'selected carry range in one Boot',
                  probability_bits_convention='-log2(probability upper bound); '
                                              'null means the bound is zero',
                  scope='range overflow under the stated uniform model; '
                        'excludes EvalMod approximation/evaluation errors '
                        'and final output precision failures',
                  results=rows)
    if args.format == 'json':
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f'h={args.hamming_weight}, N={count}, |I|<={args.max_rounding_int}, '
              f'range-overflow target per Boot=2^-{args.target_bits}, |m|<={eta}')
        print('Boot event: at least one of N coefficients exceeds the range.')
        print('These are uniform-model range-overflow bounds, '
              'not total Boot failure or output precision estimates.')
        for row in rows:
            per = row['per_coefficient_overflow_bound_bits']
            boot = row['boot_overflow_union_bound_bits']
            per_text = 'inf' if per is None else f'{per:.2f}'
            boot_text = 'inf' if boot is None else f'{boot:.2f}'
            print(f"{row['model']} event: {row['coefficient_event']}")
            print(f"  -log2(per-coefficient overflow bound)={per_text}, "
                  f"-log2(Boot overflow union bound)={boot_text}; "
                  f"meets range target={row['meets_range_target']}, "
                  f"minimum range={row['minimum_max_rounding_int']}")


if __name__ == '__main__':
    main()

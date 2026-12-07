#!/usr/bin/env python3
"""Combine primegen32 and evalmod_coeffs into a complete parameter JSON.

Defaults match the scale-35, h=32 configuration: degree-30 Han-Ki EvalMod,
three double angles (eight levels), CtS=4 and StC=3. No coefficient preset
or intermediate JSON file is needed. See generate_parameters_example.sh.
"""

import argparse
import json
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', '--output', type=pathlib.Path,
                        help='write JSON to this file (default: stdout)')
    parser.add_argument('--verbose', action='store_true',
                        help='show diagnostics from both generators')
    primes = parser.add_argument_group('prime chain (N = 2^16)')
    primes.add_argument('--log-scale', type=int, default=35)
    primes.add_argument('--normal-level', type=int, default=19,
                        help='StC input level; output level is this minus StC levels')
    primes.add_argument('--cts-level', type=int, default=4)
    primes.add_argument('--stc-level', type=int, default=3)
    primes.add_argument('--dnum', type=int, default=4)
    primes.add_argument('--evalmod-log-scale', type=int, default=58)
    primes.add_argument('--dense-hamming-weight', type=int, default=32768)
    primes.add_argument('--sparse-hamming-weight', type=int, default=32)
    primes.add_argument('--additional-main-base', type=int, default=0)
    primes.add_argument('--additional-terminal-base', type=int, default=0)
    approximation = parser.add_argument_group('EvalMod (defaults for h=32)')
    approximation.add_argument('--method', choices=['discrete', 'continuous'],
                               default='discrete')
    approximation.add_argument('--degree', type=int, default=30)
    approximation.add_argument('--num-double-angle', type=int, default=3)
    approximation.add_argument('--initial-k', type=int, default=2)
    approximation.add_argument('--log-message-ratio', type=int, default=5)
    approximation.add_argument('--max-rounding-int', type=int)
    approximation.add_argument('--domain', type=float)
    args = parser.parse_args()
    directory = pathlib.Path(__file__).resolve().parent / 'detail'

    def run(script, arguments):
        result = subprocess.run([sys.executable, '-B', str(directory / script),
                                 *arguments], capture_output=True, text=True)
        if result.returncode or args.verbose:
            sys.stderr.write(result.stderr)
        if result.returncode:
            parser.exit(result.returncode)
        return json.loads(result.stdout)

    coefficient_args = [
        args.method, '--num-double-angle', str(args.num_double_angle),
        '--degree', str(args.degree), '--initial-k', str(args.initial_k),
        '--log-message-ratio', str(args.log_message_ratio), '--format', 'json',
    ]
    if args.max_rounding_int is not None:
        coefficient_args += ['--max-rounding-int', str(args.max_rounding_int)]
    if args.domain is not None:
        coefficient_args += ['--domain', str(args.domain)]
    coefficients = run('evalmod_coeffs.py', coefficient_args)
    effective = coefficients['mod_coefficients'][:]
    while effective and effective[-1] == 0:
        effective.pop()
    evalmod_levels = (len(effective) - 1).bit_length() + args.num_double_angle

    prime_args = ['--format', 'json', '--evalmod_level', str(evalmod_levels)]
    for name in ['log_scale', 'normal_level', 'cts_level', 'stc_level', 'dnum',
                 'evalmod_log_scale', 'dense_hamming_weight',
                 'sparse_hamming_weight', 'additional_main_base',
                 'additional_terminal_base']:
        prime_args += ['--' + name, str(getattr(args, name))]
    data = run('primegen32.py', prime_args)
    data.update(coefficients)
    output = json.dumps(data, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        sys.stdout.write(output)
    else:
        args.output.write_text(output)


if __name__ == '__main__':
    main()

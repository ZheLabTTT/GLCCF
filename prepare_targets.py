import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def convert(frame, cpu_reference_mips, memory_reference_mb, length_reference_mips):
    references = [cpu_reference_mips, memory_reference_mb, length_reference_mips]
    if not np.isfinite(references).all() or min(references) <= 0:
        raise ValueError('Explicit positive reference capacities are required')
    values = frame[['real_duration', 'real_cpu_mean', 'real_mem_mean']].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid realized trace values')
    result = frame.copy()
    duration, cpu, memory = values.T
    result['cpu_mips'] = cpu * cpu_reference_mips
    result['memory_mb'] = memory * memory_reference_mb
    result['instruction_length_mi'] = np.maximum(10, np.floor(np.minimum(duration, 600) * length_reference_mips * np.maximum(cpu, 0.001)))
    return result.drop(columns=['real_duration', 'real_cpu_mean', 'real_mem_mean'])


def main():
    parser = argparse.ArgumentParser(description='Explicit simulator-derived offline target conversion')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cpu-reference-mips', required=True, type=float)
    parser.add_argument('--memory-reference-mb', required=True, type=float)
    parser.add_argument('--length-reference-mips', required=True, type=float)
    args = parser.parse_args()
    output = Path(args.output)
    if output.resolve() == Path(args.input).resolve():
        raise ValueError('Do not overwrite source data')
    result = convert(pd.read_csv(args.input), args.cpu_reference_mips, args.memory_reference_mb, args.length_reference_mips)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    output.with_suffix(output.suffix + '.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

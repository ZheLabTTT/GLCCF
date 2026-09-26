import argparse
import copy
import json
from pathlib import Path

from inference import DemandPredictor


def attach_predictions(records, predictor):
    result = []
    for row in records:
        item = copy.deepcopy(row)
        item['task']['prediction'] = predictor.predict(item['metadata'])
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--predictor', required=True)
    args = parser.parse_args()
    source, output = Path(args.input), Path(args.output)
    if source.resolve() == output.resolve():
        raise ValueError('Do not overwrite archived records')
    records = [json.loads(s) for s in source.read_text(encoding='utf-8').splitlines() if s.strip()]
    result = attach_predictions(records, DemandPredictor(args.predictor))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(row) + '\n' for row in result), encoding='utf-8')


if __name__ == '__main__':
    main()

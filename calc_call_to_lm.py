from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

def get_parser() -> ArgumentParser:
  parser = ArgumentParser()
  parser.add_argument('--file', type=Path, required=True)
  return parser

def get_result(file):
  with open(file) as f:
    data = [json.loads(line) for line in f]
  results = []
  for d in data:
    result = np.average([item['call_counts'] for item in d])
    results.append(result)
  return np.mean(results)

def main(args):
  print(get_result(args.file))

if __name__ == '__main__':
  parser = get_parser()
  main(parser.parse_args())
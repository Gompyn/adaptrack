from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

def get_parser() -> ArgumentParser:
  parser = ArgumentParser()
  parser.add_argument('--file', type=Path, required=True)
  parser.add_argument('--k', type=int, required=True)
  return parser

def pass_at_k(n, c, k):
  """
  :param n: total number of samples
  :param c: number of correct samples
  :param k: k in pass@$k

  As defined in https://arxiv.org/pdf/2107.03374.pdf
  """
  if n - c < k:
    return 1.0
  return 1.0 - np.prod(1.0 - k/np.arange(n - c + 1, n + 1))

def is_correct(item):
  return int(item['correct'])

def get_result(file, k):
  with open(file) as f:
    data = [json.loads(line) for line in f]
  results = []
  for d in data:
    if k == 1:
      correct = is_correct(d[0])
    else:
      correct_num = sum(is_correct(item) for item in d[1:])
      correct = pass_at_k(len(d) - 1, correct_num, k)
    results.append(correct)
  return np.mean(results)

def main(args):
  print(get_result(args.file, args.k))

if __name__ == '__main__':
  parser = get_parser()
  main(parser.parse_args())
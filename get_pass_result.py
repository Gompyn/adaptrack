from argparse import ArgumentParser
from pathlib import Path
import json
from tempfile import mkdtemp
from subprocess import run
from shutil import rmtree

def get_parser() -> ArgumentParser:
  parser = ArgumentParser()
  parser.add_argument('--input', type=Path)
  parser.add_argument('--output', type=Path)
  parser.add_argument('--remove-temp', action='store_true', default=False)
  parser.add_argument('--temp-parent', type=Path, default=Path('/tmp'))
  return parser

def main(args):
  with args.input.open('r') as f_in:
    lines = [json.loads(line) for line in f_in]
  tempdir = Path(mkdtemp(dir=args.temp_parent))
  print('temp dir:', tempdir)
  tempdir_input = tempdir / 'input'
  tempdir_input.mkdir(parents=True)
  for i, line in enumerate(lines):
    tempdir_input_i = tempdir_input / str(i)
    tempdir_input_i.mkdir()
    for j, item in enumerate(line):
      with open(tempdir_input_i / f'{j}.json', 'x') as f_temp:
        json.dump(item, f_temp)
  tempdir_output = tempdir / 'output'
  tempdir_output.mkdir()
  command = f'podman run --rm --network=none --volume={tempdir}:{tempdir}:rw multipl-e-eval --dir={tempdir_input} --recursive --output-dir={tempdir_output}'.split(' ')
  print('running command:', command)
  run(command, check=True)
  with args.output.open('x') as f_out:
    for i, line in enumerate(lines):
      tempdir_output_i = tempdir_output / str(i)
      assert tempdir_output_i.exists(), f'output directory for line {i} does not exist'
      for j, item in enumerate(line):
        with open(tempdir_output_i / f'{j}.results.json', 'r') as f_temp:
          item_result = json.load(f_temp)
        item['status'] = item_result['results'][0]['status']
        item['correct'] = item['status'] == 'OK'
      print(json.dumps(line), file=f_out)
  if args.remove_temp:
    rmtree(tempdir)

if __name__ == '__main__':
  main(get_parser().parse_args())

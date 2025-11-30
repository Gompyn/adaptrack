import backtrack
import constrainers
import transformers
import torch
from pathlib import Path
from dataclasses import dataclass
from cachetools import cached, LRUCache
from pathlib import Path
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter, Namespace
from tqdm import tqdm
import json
from copy import deepcopy
import regex as re

from dotenv import load_dotenv
load_dotenv()

def get_parser():
  parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument("--constraint-api", type=Path, default=Path('data/tensorflow-api.json'))
  parser.add_argument("--compat-api", type=Path, default=Path('data/tfv1-function.json'))
  parser.add_argument("--template-file", type=Path, default=Path('data/tfv1-template.py'))
  parser.add_argument("--result", type=Path, required=True, help='where to store the result file')
  parser.add_argument("--configs", nargs='+', required=True, help='triplets of temperature, top-p, top-k, seperated by -; for each triplet, add xN to replicate this option N times')
  parser.add_argument("--backtrack", action='store_true', default=False, help='whether to allow backtrack')
  parser.add_argument("--no-constraint", action='store_true', default=False)
  parser.add_argument("--use-old", action='store_true', default=False)
  parser.add_argument("--bf16", action='store_true', default=False, help='whether to use bf16 precision')
  parser.add_argument("--backtrack-length", default=None, help='longest backtrack length')
  return parser

ONLY_IDEN_AND_DOT = re.compile(r'^[a-zA-Z0-9_.]*$')
GET_IDEN_AND_DOT = re.compile(r'^([a-zA-Z0-9_.]*).*$', flags=re.DOTALL | re.MULTILINE)

@dataclass
class TextConstrainer(constrainers.Constrainer):
  usable: list[str]
  tokenizer: transformers.PreTrainedTokenizer

  def __post_init__(self):
    self.restricted = [id for id in range(self.tokenizer.vocab_size) if ONLY_IDEN_AND_DOT.match(self.tokenizer.decode(id))]

  @cached(LRUCache(maxsize=16384), key=lambda self, generated: (
    tuple(self.usable), id(self.tokenizer), generated,
  ))
  def get_blocklist_by_text(self, generated: str) -> list[int]:
    if not ONLY_IDEN_AND_DOT.match(generated):
      return []
    good_terms = [term[len(generated):] for term in self.usable if term.startswith(generated)]
    blocklist = set(self.restricted)
    vocab = self.tokenizer.get_vocab()
    for key in good_terms:
      for i in range(1, len(key) + 1):
        prefix = key[:i]
        try:
          id = vocab[prefix]
          blocklist.remove(id)
        except:
          pass
    return list(blocklist)

  def get_blocklist(self, tokens: list[int]) -> list[int]:
    generated = self.tokenizer.decode(tokens)
    return self.get_blocklist_by_text(generated).copy()

class FakeConstrainer(constrainers.Constrainer):
  def __init__(self):
    pass
  def get_blocklist(self, _):
    return []

COMPAT_PREFIX = 'compat.v1.'

@torch.no_grad()
def main(args: Namespace):
  args.result.parent.mkdir(parents=True, exist_ok=True)
  with open(args.result, 'x') as f_out:
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.no_constraint:
      constrainer = FakeConstrainer()
    else:
      with open(args.constraint_api) as f:
        apis = json.load(f)
      if args.use_old:
        apis = [api[len(COMPAT_PREFIX):] for api in apis if api.startswith(COMPAT_PREFIX)]
      apis = ['.' + api for api in apis]
      constrainer = TextConstrainer(apis, tokenizer)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = transformers.AutoModelForCausalLM.from_pretrained(
      args.model,
      trust_remote_code=True,
      device_map='auto',
      **({'torch_dtype': torch.bfloat16} if args.bf16 else {}),
    )
    # model = model.to(device)
    model.eval()
    with open(args.compat_api) as f:
      data = json.load(f)
    with open(args.template_file) as f:
      template = f.read()
    configs = [
      [[float(x) for x in config.split('-')]]
        if 'x' not in config else
      [[float(x) for x in config.split('x')[0].split('-')]] * int(config.split('x')[1])
      for config in args.configs
    ]
    configs = [c for config in configs for c in config]
    configs = [backtrack.GenConfig(temperature=temperature, top_p=top_p, top_k=int(top_k)) for temperature, top_p, top_k in configs]
    for datum in (pbar := tqdm(data)):
      short_name = datum.split('.')[-1]
      long_name = datum
      input = template.format(short_name=short_name, long_name=long_name)
      if args.use_old:
        oracle = '.' + long_name
      else:
        oracle = '.' + COMPAT_PREFIX + long_name
      tokenized = tokenizer.encode(input, return_tensors='pt')[0]
      tokenized = tokenized.to(device)
      def get_result():
        def criteria(tokens):
          if tokens[-1] == tokenizer.eos_token_id:
            return backtrack.SequenceState.FINISHED
          decoded = tokenizer.decode(tokens)
          if not ONLY_IDEN_AND_DOT.match(decoded):
            return backtrack.SequenceState.FINISHED
          return backtrack.SequenceState.NOT_FINISHED
        results = []
        def save_result(content: dict):
          decoded = tokenizer.decode(content['tokens'], skip_special_tokens=True)
          match = GET_IDEN_AND_DOT.match(decoded)
          assert match, repr(decoded)
          decoded = match.group(1)
          results.append({
            'input': content['input'],
            'config': content['config'],
            'tokens': content['tokens'],
            'decoded': decoded,
            'correct': oracle == decoded,
            'call_counts': content['call_counts']
          })
        def sample_result(config: backtrack.GenConfig):
          while True:
            for content in backtrack.generation_yielder(
              backtrack.generate(tokenized, model, constrainer, config, cache_size=0, longest_backtrack=int(args.backtrack_length) if args.backtrack_length is not None else None),
              criteria,
              backtrack=args.backtrack,
            ):
              if isinstance(content, dict):
                content['config'] = f'{config.temperature}-{config.top_p}-{config.top_k}'
                content['input'] = input
                if 'prompt' in content:
                  del content['prompt']
                return content
        for i, config in enumerate(configs):
          pbar.set_postfix(current=i)
          result = sample_result(config)
          save_result(result)
        print(json.dumps(results), file=f_out, flush=True)
      get_result()

if __name__ == '__main__':
  try:
    main(get_parser().parse_args())
  except:
    import pdb
    pdb.post_mortem()

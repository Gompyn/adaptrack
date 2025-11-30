from backtrack import GenConfig, Prompt, SequenceState, generate, generation_yielder
from constrainers import Constrainer
import transformers
from tokenizers import Tokenizer
from datasets import load_dataset
import torch
from pathlib import Path
from dataclasses import dataclass, field
from cachetools import cached, LRUCache
from functools import cached_property, cache
from pathlib import Path
from argparse import ArgumentParser, ArgumentDefaultsHelpFormatter, Namespace
from tqdm import tqdm
import json
from typesafe_llm.parser.parser_ts import custom_end_initial_state, incremental_ts_parse, standalone_function_state
from typesafe_llm.parser.parser_base import IncrementalParserState
from typesafe_llm.trie import Trie
from collections import OrderedDict
from threading import Timer
from _thread import interrupt_main

from dotenv import load_dotenv
load_dotenv()

def get_parser():
  parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
  parser.add_argument("--model", type=Path, required=True)
  parser.add_argument("--data", type=str, required=True)
  parser.add_argument("--result", type=Path, required=True, help='where to store the result file')
  parser.add_argument("--configs", nargs='+', required=True, help='triplets of temperature, top-p, top-k, seperated by -')
  parser.add_argument("--backtrack", action='store_true', default=False, help='whether to allow backtrack')
  parser.add_argument("--no-constraint", action='store_true', default=False)
  parser.add_argument("--approximate-p", type=float, default=1.0)
  parser.add_argument("--start-at", type=int, default=0, help='number of samples to skip at the beginning')
  parser.add_argument("--end-at", type=int, default=100000000000000000000000000)
  return parser

@dataclass
class StateManager:
  states: OrderedDict[str, IncrementalParserState] = field(default_factory=OrderedDict)
  initial: IncrementalParserState = field(default_factory=lambda: custom_end_initial_state(None, dict()))

  def __post_init__(self):
    self.states[''] = self.initial

  def setitem(self, key: str, value: IncrementalParserState):
    self.states[key] = value

  def get(self, previous: str) -> IncrementalParserState:
    if previous in self.states:
      self.states.move_to_end(previous, last=True)
      return self.states[previous]
    for index in range(len(previous), -1, -1):
      prefix = previous[:index]
      if prefix in self.states:
        self.states.move_to_end(prefix, last=True)
        state = self.states[prefix]
        break
    else:
      assert False, f"State for {previous} not found in states"
    if not state:
      return state
    timer = Timer(60, interrupt_main)
    in_time = True
    try:
      timer.start()
      state = incremental_ts_parse(state, previous[len(prefix):])
    except KeyboardInterrupt:
      in_time = False
    finally:
      timer.cancel()
    assert in_time, f"Parsing {previous} took too long, this is likely a bug in the parser"
    assert len(state.active_states) <= 10000, "Too many active states, this is likely a bug in the parser"
    self.setitem(previous, state)
    return state

  def cut(self, previous: str) -> str | None:
    if previous in self.states:
      self.states.move_to_end(previous, last=True)
      state = self.states[previous]
      if any(s.accept for s in state.active_states):
        return state.parsed_code + '\n'
      return None
    for index in range(len(previous), -1, -1):
      prefix = previous[:index]
      if prefix in self.states:
        self.states.move_to_end(prefix, last=True)
        state = self.states[prefix]
        break
    else:
      assert False, f"State for {previous} not found in states"
    if not state:
      return None
    later = previous[len(prefix):]
    for i, char in enumerate(later):
      prefix2 = prefix + later[:i+1]
      state = incremental_ts_parse(state, char)
      if not state:
        self.setitem(prefix2, state)
        return None
      if any(s.accept for s in state.active_states):
        self.setitem(prefix2, state)
        return state.parsed_code + '\n'
    self.setitem(previous, state)
    return None

def wrapped_incremental_parse(state: IncrementalParserState, chars: str):
  try:
    return incremental_ts_parse(state, chars, print_failure_point=False)
  except AttributeError:
    return None

class TypeConstrainer(Constrainer):
  def __init__(self, tokenizer: transformers.PreTrainedTokenizer):
    self.tokenizer = tokenizer
    self.prompt: str | None = None
    self.states = StateManager()

  @cached_property
  def logit_length(self) -> int:
    return len(self.tokenizer)

  @cached_property
  def vocab_ids(self) -> tuple[int, ...]:
    return tuple(sorted(self.tokenizer.get_vocab().values()))

  @cached_property
  def special_ids(self) -> set[int]:
    return set(self.tokenizer.all_special_ids)

  @cached_property
  def vocab_ids_set(self) -> set[int]:
    return set(self.vocab_ids)

  @cached_property
  def eos_id(self) -> int:
    return self.tokenizer.eos_token_id # type: ignore

  @cached(LRUCache(maxsize=16), key=lambda self: self.prompt)
  def get_prompt_tokens(self) -> list[int]:
    assert self.prompt is not None, "Prompt must be set before calling get_prompt_tokens"
    return self.tokenizer.encode(self.prompt, add_special_tokens=False)

  @cached(LRUCache(maxsize=16384), key=lambda self: self.prompt)
  def get_last_prompt_id(self) -> int:
    assert self.prompt is not None, "Prompt must be set before calling get_last_prompt_id"
    return self.get_prompt_tokens()[-1]

  def my_reset(self, prompt: str):
    self.prompt = prompt
    self.states = StateManager()
    try:
      from typesafe_llm.parser.util import my_cache_clear
      my_cache_clear()
    except ImportError:
      pass

  @cached_property
  def underlying_tokenizer(self) -> Tokenizer:
    return self.tokenizer._tokenizer # type: ignore

  @cached(LRUCache(maxsize=16384), key=lambda self, last_token: (id(self.tokenizer), last_token))
  def vocab_after(self, last_token: int) -> tuple[str, ...]:
    token_ids = [[last_token, vocab_id] for vocab_id in self.vocab_ids_set - self.special_ids]
    prefix = self.underlying_tokenizer.decode([last_token])
    new_out = self.underlying_tokenizer.decode_batch(token_ids, skip_special_tokens=False)
    diffs = []
    for i in range(len(token_ids)):
      diff = new_out[i][len(prefix) :]
      diffs.append(diff)
    return tuple(diffs)

  @cached(LRUCache(maxsize=1024))
  @staticmethod
  def get_trie(vocab: tuple[str, ...]) -> Trie:
    return Trie.from_vocabulary(vocab, enforce_token_maximality=False)

  @cached(LRUCache(maxsize=16384), key=lambda self, tokens: (self.prompt, tuple(tokens)))
  def get_blocklist(self, tokens: list[int]):
    assert self.prompt is not None, "Prompt must be set before calling get_blacklist"
    current_str = self.underlying_tokenizer.decode(self.get_prompt_tokens() + tokens, skip_special_tokens=False)
    current_state = self.states.get(current_str)
    assert bool(current_state), f"state of {current_str} is invalid"
    if tokens:
      current_vocab = self.vocab_after(tokens[-1])
    else:
      current_vocab = self.vocab_after(self.get_last_prompt_id())
    trie = TypeConstrainer.get_trie(current_vocab)
    allowed_tokens = trie.antimonotonic_filter(wrapped_incremental_parse, current_state)
    blacklist: set[int] = self.vocab_ids_set - set(i for i, _ in allowed_tokens) # type: ignore
    eos_ok = any(s.accept for s in current_state)
    if eos_ok:
      blacklist.remove(self.eos_id)
    return list(blacklist)

  def ask_token(self, tokens: list[int], token: int) -> bool:
    assert self.prompt is not None, "Prompt must be set before calling ask_token"
    assert set(tokens) & self.special_ids == set(), "Tokens must not contain special tokens"
    if token not in self.special_ids:
      current_str = self.underlying_tokenizer.decode(self.get_prompt_tokens() + tokens + [token], skip_special_tokens=False)
      current_state = self.states.get(current_str)
      return bool(current_state)
    if token != self.eos_id:
      return False
    current_str = self.underlying_tokenizer.decode(self.get_prompt_tokens() + tokens, skip_special_tokens=False)
    current_state = self.states.get(current_str)
    return any(s.accept for s in current_state)

@dataclass
class FakeConstrainer(Constrainer):
  tokenizer: transformers.PreTrainedTokenizer
  prompt: str | None = None
  def get_blocklist(self, _): # type: ignore
    return []
  def my_reset(self, prompt):
    self.prompt = prompt
  def get_prompt_tokens(self):
    return self.tokenizer.encode(self.prompt, add_special_tokens=False)

cut_manager = StateManager()

@torch.no_grad()
def main(args: Namespace):
  args.result.parent.mkdir(parents=True, exist_ok=True)
  with open(args.result, 'x') as f_out:
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.no_constraint:
      constrainer = FakeConstrainer(tokenizer)
    else:
      print('initializing constrainer...')
      constrainer = TypeConstrainer(tokenizer)
      print('initialization done')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
    model.resize_token_embeddings(len(tokenizer))
    model = model.to(device)
    model.eval()
    # model.resize_token_embeddings(len(tokenizer))
    configs = [
      [[float(x) for x in config.split('-')]]
        if 'x' not in config else
      [[float(x) for x in config.split('x')[0].split('-')]] * int(config.split('x')[1])
      for config in args.configs
    ]
    configs = [c for config in configs for c in config]
    configs = [GenConfig(temperature=temperature, top_p=top_p, top_k=int(top_k)) for temperature, top_p, top_k in configs]
    data = load_dataset(args.data, split='test')
    for i, datum in enumerate(pbar := tqdm(data)):
      if i < args.start_at or i >= args.end_at:
        continue
      cut_manager = StateManager(initial=standalone_function_state())
      input = datum['prompt']
      constrainer.my_reset(input)
      assert datum['language'] == 'ts', datum['language']
      tokenized = tokenizer.encode(input, return_tensors='pt')[0]
      tokenized_list: list[int] = tokenized.tolist()
      tokenized = tokenized.to(device)
      prompt_info: Prompt | None = None
      stop_tokens: list[str] = datum['stop_tokens']
      results = []
      def get_result():
        nonlocal prompt_info
        def criteria(tokens):
          if tokens[-1] == tokenizer.eos_token_id:
            return SequenceState.FINISHED
          if not args.no_constraint:
            cut = cut_manager.cut(tokenizer.decode(tokenized_list + tokens, skip_special_tokens=True))
            if cut is not None:
              return SequenceState.FINISHED
          decoded = tokenizer.decode(tokens, skip_special_tokens=True)
          if any(stop_token in decoded for stop_token in stop_tokens):
            return SequenceState.FINISHED
          if len(tokens) > 500:
            return SequenceState.FINISHED
          return SequenceState.NOT_FINISHED
        def save_result(content: dict):
          decoded: str = tokenizer.decode(tokenized_list + content['tokens'], skip_special_tokens=True)
          if args.no_constraint or (cut := cut_manager.cut(decoded)) is None:
            decoded = decoded[len(input):]
            for stop_token in stop_tokens:
              if stop_token in decoded:
                decoded = decoded.split(stop_token)[0]
          else:
            decoded = cut[len(input):]
          result = datum.copy()
          result['completions'] = [decoded]
          results.append(result)
        def sample_result(config: GenConfig):
          nonlocal prompt_info
          while True:
            for content in generation_yielder(
              generate(tokenized, model, constrainer, config, cache_size=0, prompt_info=prompt_info, approximate_p=args.approximate_p),
              criteria,
              backtrack=args.backtrack,
            ):
              if isinstance(content, dict):
                content['config'] = f'{config.temperature}-{config.top_p}-{config.top_k}'
                if prompt_info is None:
                  prompt_info = content['prompt']
                del content['prompt']
                return content
        for j, config in enumerate(configs):
          pbar.set_postfix(current=j)
          count = 0
          while True:
            if j == 0 and count >= 20:
              print(f'giving up on sample {i} on first config (greedy) after {count} tries')
              save_result({'tokens': []})
              break
            try:
              result = sample_result(config)
              save_result(result)
              break
            except AssertionError:
              print(f'retrying sample {i} due to assertion error')
              constrainer.my_reset(input)
              nonlocal cut_manager
              cut_manager = StateManager(initial=standalone_function_state())
              count += 1
        print(json.dumps(results), file=f_out)
      get_result()
      del prompt_info

if __name__ == '__main__':
  main(get_parser().parse_args())

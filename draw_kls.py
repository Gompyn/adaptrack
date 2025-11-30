import pickle
import json
import math
import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path
from stream_unzip import stream_unzip
from constrainers import Constrainer
from datasets import load_dataset
from transformers import AutoTokenizer
from run_rq3 import MAX_NEW_TOKENS
from transformers_cfg.token_grammar_recognizer import AbsTokenRecognizer
from constrainers import TokenRecognizerConstrainer
from collections import Counter
from copy import deepcopy
import math
from tqdm import tqdm
import pickle
import gzip

METHODS = ['mine', 'gad', 'gcd']
NAMES = {
    'mine': 'AdapTrack',
    'gad': 'ASAp',
    'gcd': 'Constrained decoding'
}
SPLITS = ['SLIA', 'BV4', 'CP', 'binary']
COLORS = {
    'mine': '-r',
    'gad': '--g',
    'gcd': ':b'
}

def get_timer(filename: bytes) -> int:
    return int(filename.split(b'_')[1].split(b'.')[0])

def tqdm_wrap_binary_file(path: Path, chunk_size: int=1024*1024*2, **kwargs):
    with tqdm(total=path.stat().st_size, unit='B', unit_scale=True, **kwargs) as pbar:
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(chunk_size), b''):
                pbar.update(len(chunk))
                yield chunk

def estimate_dist(path: Path, constrainer: Constrainer, eos: int = 2):
    file = path / 'estimate_dist.json.gz'
    if file.exists():
        with gzip.open(file, 'rb') as f:
            return {tuple(k): v for k, v in json.loads(f.read().decode())}
    logits = dict()
    sequences = set()
    for x in METHODS:
        logs = path / f'{x}_logs.zip'
        for file_name, file_size, unzipped_chunks in stream_unzip(tqdm_wrap_binary_file(logs, desc=f'processing {x}')):
            if file_name.startswith(b'tokens_'):
                tokens = pickle.loads(b''.join(unzipped_chunks))
                timer_new = get_timer(file_name)
                try:
                    assert timer_new == timer + 1
                except NameError:
                    pass
                timer = timer_new
            else:
                assert file_name.startswith(b'logits_')
                logit = pickle.loads(b''.join(unzipped_chunks))
                timer_new = get_timer(file_name)
                try:
                    assert timer_new == timer
                except NameError:
                    pass
                timer = timer_new
                if not torch.is_tensor(logit):
                    continue
                blocklist = constrainer.get_blocklist(tokens)
                passlist = set(range(len(logit))) - set(blocklist)
                logit -= logit.logsumexp(dim=-1) # normalize
                for i in passlist:
                    l = logit[i].item()
                    index = tuple(tokens) + (i,)
                    if index not in logits:
                        logits[index] = l
                    if i == eos:
                        sequences.add(index)
        del timer
    result = {seq: sum(logits[seq[:i+1]] for i in range(len(seq))) for seq in sequences}
    with gzip.open(file, 'wb') as f:
        f.write(json.dumps(list(result.items())).encode())
    return result

def KL_between(probs, logits):
    sum_probs = sum(probs.values())
    qlogq = sum(prob * math.log(prob) for prob in probs.values())
    qlogp = sum(prob * logits[tokens] for tokens, prob in probs.items())
    return (qlogq - qlogp) / sum_probs - math.log(sum_probs)

def count_appearance_all(answers, all_dict):
    tokens_count = Counter()
    tokens_history: list[Counter] = []

    for answer in tqdm(answers):
        tokens = tuple(answer['tokens'])

        tokens_count[tokens] += 1

        tokens_history.append(deepcopy(tokens_count))

    kls = []

    N = len(answers) // 4

    for i in range(N, len(answers)):
        count_suffix = tokens_history[i] - tokens_history[i - N]
        kl = KL_between(count_suffix, all_dict)
        kls.append(kl)

    KL = KL_between(tokens_count, all_dict)
    return kls, KL

def read_answers(path):
    answers = []
    with open(path, "r") as f:
        lines = f.readlines()

    for line in lines:
        if len(line) > 0:
            answers.append(json.loads(line))

    return answers

def draw_kl(kls, path: Path):
    xs = range(len(kls['mine']))
    plt.cla()
    for method in METHODS:
        plt.plot(xs, kls[method], COLORS[method], label=NAMES[method])
    plt.legend()
    plt.savefig(path, bbox_inches='tight')
    plt.close()

def save_fig(path: Path, constrainer: Constrainer, eos: int):
    answers = {method: read_answers(path / f'{method}_samples.jsonl') for method in METHODS}

    # Estimate correct distribution
    original_logit = estimate_dist(path, constrainer, eos)

    # Compute KL divergence for last N samples
    results = {method: count_appearance_all(answer, original_logit) for method, answer in answers.items()}
    kls = {method: kl for method, (kl, KL) in results.items()}
    KLs = {method: KL for method, (kl, KL) in results.items()}

    # KL divergence
    draw_kl(kls, path / 'kl.png')

    return KLs, kls

def main():
    tokenizer = AutoTokenizer.from_pretrained("mistralai/mistral-7b-instruct-v0.2")
    tokenizer.pad_token = tokenizer.eos_token

    datasets = {split: load_dataset("ebmoon/GAD-dataset", split=split) for split in SPLITS if split != 'binary'}
    datasets['binary'] = [{
        'id': '0',
        'grammar': 'root   ::= s\ns      ::= "10111" | "10001" | "10010" | "11001" | "10011" | "11110" | "10101" | "11111" | "11101" | "00000" | "11100" | "11010" | "10110" | "10000" | "11011" | "10100" | "11000"',
    }]

    all_kls = dict()

    for SPLIT in SPLITS:
        RESULT_PATH = Path(f"results/{SPLIT}")

        dataset = datasets[SPLIT]
        KLs = dict()
        kls = dict()

        for data in dataset:
            id = data['id']
            print(f'running at {SPLIT} {id}')
            grammar = data['grammar']
            recognizer = AbsTokenRecognizer(grammar, tokenizer, "root")
            constrainer = TokenRecognizerConstrainer(recognizer, MAX_NEW_TOKENS)
            KL, kl = save_fig(RESULT_PATH / id, constrainer, tokenizer.eos_token_id)

            for method in METHODS:
                if method not in KLs:
                    KLs[method] = []
                KLs[method].append(KL[method])
                if method not in all_kls:
                    all_kls[method] = []
                all_kls[method].append(KL[method])
                if method not in kls:
                    kls[method] = []
                kls[method].append(kl[method])

        # average KL
        for method in METHODS:
            print(f'average KL for {method} on {SPLIT} is {np.mean(KLs[method])}')

        # average kl drawing
        draw_kl({method: np.mean(kls[method], axis=0) for method in METHODS}, RESULT_PATH / 'kl_avg.png')

    for method in METHODS:
        print(f'average KL for {method} is {np.mean(all_kls[method])}')

if __name__ == "__main__":
    main()
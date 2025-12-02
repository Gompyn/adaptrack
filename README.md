# AdapTrack

This is the code and supplementary material for the paper "AdapTrack: Constrained Decoding without Distorting LLM's Output Intent".
The supplementary material is available at `supp.pdf`.
Other parts of this README discusses how to reproduce the results of the paper.

## Requirements

The requirements are listed in `environment.yml`. You can install them using conda:

```bash
conda env create -f environment.yml
```

## Algorithm

The main algorithm is available in `backtrack.py`.
The `GenTree` class is used for the generation, with the methods `from_tokens`, `set_to_tokens`, `new_sample` and `go_on` to control the generation process.
The `generate` and `generation_yielder` is two wrappers for the generation process.

The interface for the constrainer is available in `constrainers.py`.
The `Constrainer` class is the base class for all constrainers, with the `get_blocklist` method to return the blocklist given the current context.

## Data

There are two new datasets proposed in the paper: `TFv1` and `TFv1Real`.
They are available in the `data` folder.

### TFv1

- `tfv1-template.py`: The template used to generate the dataset. The `{short_name}` is replaced by the last part of API names (e.g. `mean_pairwise_squared_error`), and `{long_name}` is replaced by the full API name with `tf.compat.v1.` removed (e.g. `losses.mean_pairwise_squared_error`).
- `tfv1-function.json`: The filtered `tf.compat.v1` functions from the TensorFlow 2.16.0 documentation. The prefix `tf.compat.v1.` is removed.
- `tensorflow-api.json`: The full list of all TensorFlow 2.6.0 APIs.

### TFv1Real

- `tfv1-real.jsonl`: The real-world dataset collected from GitHub repositories. Each line is a JSON object with the following fields:
  - `code`: The whole file content.
  - `position`: The position of the API in the file, starting at `t` of `tf`.
  - `prefix`: The context before the API, used as input to the model, stopping at `tf`.
  - `oracle`: The API name to predict, with `tf` removed.

## Inference

The inference code is available at `run_tfv1.py`, `run_tfv1real.py`, `run_ts.py` and `run_dsl.py`.

### TFv1

To run the inference on TFv1 for a specific model, use the following command:

```bash
python run_tfv1.py --model <model-name> --result <result-file> --configs {space-separated sequence of <temperature>-1-<top-k>x<count>} [--backtrack | --no-constraint] [--use-old] [--bf16] [--backtrack-length <length>]
```

Options enclosed by `[]` are optional.

By default this gives results of constrained decoding.
Add `--backtrack` to get results of AdapTrack.
Add `--no-constraint` to get results of unconstrained decoding.
Use `--backtrack-length` to limit the distance of backtracking.

By default this gives results in TensorFlow v2 setting.
Add `--use-old` to get results in TensorFlow v1 setting.

### TFv1Real

To run the inference on TFv1Real for a specific model, use the following command:

```bash
python run_tfv1real.py --model <model-name> --result <result-file> --configs {space-separated sequence of <temperature>-1-<top-k>x<count>} [--backtrack | --no-constraint] [--bf16] [--backtrack-length <length>]
```

### HumanEval & MBPP

To run the inference of TypeScript code generation dataset, use the following command:

```bash
python run_ts.py --model <model-name> --result <result-file> --configs {space-separated sequence of <temperature>-1-<top-k>x<count>} [--approximate-p <approximate-p>] [--backtrack | --no-constraint] 
```

`<approximate-p>` is a floating-point parameter between 0 and 1, controlling how much probability should be calculated as the approximation of current constraint. In RQ3, this value is 0.95.

### DSL datasets

To run the inference for DSL datasets, use the following command:

```bash
python run_dsl.py
```

The results are stored in the `results` folder.

## Evaluation

### EM@k

The evaluation code for EM@k is available in `calc_em_at_k.py`.
To calculate the average EM@k for a specific result file, use the following command:

```bash
python calc_em_at_k.py --file <file> --k <k>
```

### pass@k

To calculate the pass@k for a specific result file, you should first download the evaluation PodMan environment from MultiPL-E.

```bash
podman pull ghcr.io/nuprl/multipl-e-evaluation
podman tag ghcr.io/nuprl/multipl-e-evaluation multipl-e-eval
```

Then you can run `get_pass_result.py` to get the results of running test cases.
Note that this might take quite some time to finish.

```bash
python get_pass_result.py --input <inference-result> --output <output-file>
```

Finally, you can run `calc_em_at_k.py` to get pass@k.

```bash
python calc_em_at_k.py --file <output-file> --k <k>
```

### Calls to LM

The code for calculating the number of calls to the LM is available in `calc_calls_to_lm.py`.
To calculate the average number of calls to the LM for a specific result file, use the following command:

```bash
python calc_calls_to_lm.py --file <file>
```

### KL Divergence

The code for calculating the KL divergence and draw the figure is available in `draw_kls.py`.

Use the following command to draw the figure and calculate the KL divergence:

```bash
python draw_kls.py
```

This will read the results from the `results` folder and draw the figure in the same folder.

# OSWorld 2.1 Offline
 
**82 tasks · OpenCode 1.19.5 · Vision CLv1 (550B) · optional continual learning**
 
## What we're testing
 
This repo runs OSWorld 2.1 against **Vision CLv1**, AIVOCO's 550-billion-parameter continual learning model.
 
Most models are static: their weights are fixed once training ends, and anything they pick up during a task disappears when the context window closes. Vision CLv1 is built to keep learning after deployment. It updates its weights at inference time, from the live environment it is working in, so what it learns on one step carries into the next.

More on the model: [aivoco.com/visionclv1](https://aivoco.com/visionclv1)
 
**Try the continual learning model API:** [lab.vispark.in](https://lab.vispark.in/#vision)

## Start

1. Install Python 3.9+, Git, and uv. Have Node.js with npm available if OpenCode 1.19.5 is absent. The launcher installs its pinned OpenCode locally when needed.
2. Set `VISPARK_LAB_API` in this repository’s `.env`. Copy `.env.example` if needed. Accept both Hugging Face access agreements and set `HF_TOKEN` in `.env` or sign in with `uvx --from huggingface_hub hf auth login`. The launcher downloads the pinned task files and assets on first run.
3. Use the official Docker desktop image on a Linux host with KVM, or configure the official AWS desktop profile and set `OSWORLD_PROVIDER=aws` in `.env`. Use `AWS_PROFILE` to select a named AWS profile. If your environment uses the OSWorld mock websites, set `WEBSITE_HOST_SUFFIX` in the same file.
4. Double-click `Start.command` or run `./start` to run all 82 tasks. Set `BENCH_WORKERS` in `.env` to change default concurrency when continual learning is off.

```sh
./start --plan          # List the offline tasks without API calls
./start --prepare       # Fetch the upstream version, tasks, and assets without inference
./start --task 001      # Run a single desktop task
```

OpenCode sees screenshots and selects actions. OSWorld executes the actions and runs the official evaluator. Each task starts with a fresh OpenCode session.

## Continual learning

Set `CONTINUAL_LEARNING=on` or `CONTINUAL_LEARNING=off` in this repo’s `.env` for one-click runs. The default is on. You can override it for a single run:

```sh
./start --continual-learning
./start --no-continual-learning
./start --plan --no-continual-learning
```

With continual learning on, each benchmark run starts with empty weights. Each task starts with a fresh conversation and inherits the latest weights from the run. Tasks run sequentially with `--workers 1`. Repeat `--task` in the order you want, including any task you want to revisit. A revisit inherits the latest weights, including learning from intervening tasks. Weights are discarded when the run ends.

With continual learning off, tasks can run in parallel. `run.json` records the selected mode and task list.

## Results

With continual learning on, each attempt’s harness output is under `results/<run>/attempts/<number>/`, in execution order.

Open `results/<run>/summary.json` for partial credit, strict completion, and ungraded tasks. `run.json` records the release, settings, and task IDs. The same directory contains the official task results and Vision usage.

[Official OSWorld setup](https://github.com/xlang-ai/OSWorld-V2#download-task-classes-and-assets)

# hot-experts

Runs large Mixture-of-Experts language models on a 2019 Intel MacBook with a 4 GB graphics card.

[![hot-experts front page](docs/images/cover.webp)](https://harris-py.github.io/projects/hot-experts.html)

![Animation: busy experts move to the GPU, then a speed comparison of 30.5 against 26.0 tokens per second](docs/images/how-it-works.gif)

## How it works

1. **Profile.** Count which parts of the model ("experts") are used most.
2. **Plan.** Choose the busy ones that fit in graphics memory.
3. **Run.** The GPU handles the busy experts while the CPU handles the rest, and the outputs are added.

It is a set of five patches for [llama.cpp](https://github.com/ggml-org/llama.cpp), using Vulkan through MoltenVK.

## Results

| Model | Standard llama.cpp, best layout | hot-experts |
|---|---|---|
| LFM2 8B | 26.0 tokens/s | **30.5 tokens/s** (17% faster, average of 3 runs) |
| LFM2.5 24B | about 14 tokens/s | about 14 tokens/s (level) |

Output matches standard llama.cpp for the same weights. Method and all measurements: [docs/RESULTS.md](docs/RESULTS.md).

## Run it

Needs an Intel Mac with an AMD GPU and [Homebrew](https://brew.sh). 32 GB of RAM is recommended.

```bash
brew install cmake molten-vk vulkan-headers vulkan-loader shaderc
git clone https://github.com/Harris-py/hot-experts.git
cd hot-experts
scripts/setup.sh                                    # builds patched llama.cpp, 15 to 30 minutes
scripts/fetch-models.sh scripts/models/lfm2-8b.txt  # 5 GB download
```

Then profile, plan and run with [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md).

## Limits

- Research prototype, measured on one laptop that slows down when hot.
- It helps only when a few experts do most of the work. On the 24B model the work is spread too evenly.

## More

[Full details](docs/DETAILS.md) · [Architecture](docs/ARCHITECTURE.md) · [Field guide](docs/FIELD-GUIDE.md) · [Related work](docs/RELATED-WORK.md) · [Roadmap](docs/ROADMAP.md) · [Lab notebook](research/NOTEBOOK.md)

[MIT License](LICENSE). Built on llama.cpp and inspired by [Strata](https://github.com/Niko1221/Strata), both MIT. Full credits are in [NOTICE](NOTICE).

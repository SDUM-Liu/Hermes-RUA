# Embodied Agent Framework

An agent application for general conversation and embodied experiments. Hermes v0.23.4 runs the conversation and supplies models, context, memory, delegation and clients. A shared device runtime connects that agent to a fake backend or a pair of Piper arms. The default is fake.

## Run on jszx2

```bash
cd /mnt/data/geqingyu/workspace/embodied-agent-framework
.venv/bin/embodied demo
.venv/bin/embodied demo fake
.venv/bin/python -m unittest discover -s tests -v
```

Both demos run the actual Hermes agent against a local model fixture. The second executes ten model-selected fixture calls through Hermes, including observation, simulated movement, gripper feedback and release. A configured model can run `embodied run --model MODEL --provider PROVIDER --session SESSION "task"`. Reusing the session restores its conversation. Desktop and gateway integration use the Hermes plugin entry point and the same Unix runtime.

## Documentation

[Getting started](docs/getting-started.md) · [Architecture](ARCHITECTURE.md) · [Device contract](docs/embodied-runtime.md) · [Tools](docs/tools.md) · [Validation and remaining work](docs/evaluation.md) · [Phase ledger](architecture/phases.md).

## License

Released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for Hermes and Piper-Craft attribution.

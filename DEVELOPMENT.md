# Development

Bootstrap from the pinned Hermes source and its upstream uv.lock with scripts/bootstrap.sh. Run `.venv/bin/python -m unittest discover -s tests -v`. Test agent processes have separate Hermes profiles because Hermes configures process-global scratch directories. Integration fixtures serve Chat Completions and Responses on an ephemeral loopback port. Use the source distribution's supported Python 3.14 for Hermes and the site SDK interpreter for Piper.

The ports for expansion are the Hermes registry, the Tool catalog and backend methods in [robot backends](docs/robot-backends.md). Prefer upstream extension points for provider, memory, plugin and gateway functionality. A new robot implements the device contract and adds hardware-independent fixture tests.

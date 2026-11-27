# Getting started

On jszx2, enter the project root and run `.venv/bin/embodied demo fake`. The output includes the model reply and the actual simulated state returned by the registry. `embodied demo` runs a hardware-independent general conversation.

For your own model, configure the project Hermes profile using `.venv/bin/embodied setup` or the provider's normal environment credential. Then run `.venv/bin/embodied run --provider PROVIDER --model MODEL --session my-task "instruction"`. Reuse the same session ID on the next invocation.

The following starts a physical broker on demand. It opens SDK connections on device use. Both shells must use the same absolute state and socket paths.

```bash
export EMBODIED_HOME="$PWD/.state"
export EMBODIED_SOCKET="$EMBODIED_HOME/runtime.sock"
export EMBODIED_DEVICE="$PWD/config/jszx2.json"
.venv/bin/embodied serve
```

In a second shell set the same variables and run the agent. Closing the foreground broker with Ctrl-C terminates pending requests using the runtime stop path. Gateway or desktop clients may use the installed Hermes plugin and the same socket. No broker service is installed at boot.

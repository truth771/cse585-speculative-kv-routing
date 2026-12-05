"""Run the hardware gates and write one machine-readable verdict per gate.

Each gate writes ``results/gates/NAME.json`` with every measured value, the
criteria and a verdict. Verdicts are ``pass``, ``fail``, ``probe`` (the direct-D probe),
``insufficient_coverage`` (staging gain) or ``pending`` (inputs not measured yet).
Worker logs and raw responses stay under ``runs/gates/<NAME>-<time>/``.

Gates drive vLLM directly over HTTP with ``bench.client``. The equivalence and
functional gates instead replay sessions through the routing proxy with ``deploy.run``. A gate that
starts workers first checks that no GPU compute process is running. It always
stops its workers on exit.

- ``verdict`` owns the check record and the verdict file.

- ``deployment`` starts and stops worker deployments and opens clients.

- ``sequences`` builds the correctness prompts and the plain-server references.

- ``pd_correctness`` runs the prefix-cache, transfer and staged-reuse checks and the direct-D probe.

- ``bringup`` runs the bring-up check and the same-GPU NIXL probe.

- ``replays`` runs output equivalence and functional runs through the proxy. Output
  equivalence, like staging gain, is reported but does not block later work.

- ``scores`` scores retention, interference, link and staging gain from microbenchmark output.
"""

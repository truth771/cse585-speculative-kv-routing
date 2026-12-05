"""Time a NIXL UCX READ of GPU memory between two processes.

Usage: python nixl_pair.py <workdir> <target|initiator> <cuda device index> [MB]
The target registers a filled buffer and publishes metadata; the initiator reads it.
"""
import json
import os
import pickle
import sys
import time
from pathlib import Path

import torch
from nixl._api import nixl_agent, nixl_agent_config

work, role, dev = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
mb = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
op = os.environ.get("NIXL_OP", "READ")
torch.cuda.set_device(dev)
buf = torch.full((mb * 1024 * 1024,), 7 if role == "target" else (9 if op == "WRITE" else 0), dtype=torch.uint8, device=f"cuda:{dev}")
ucx_params = json.loads(os.environ.get("NIXL_UCX_PARAMS", "{}"))
if ucx_params:
    agent = nixl_agent(role, nixl_agent_config(backends=[]))
    agent.create_backend("UCX", ucx_params)
else:
    agent = nixl_agent(role, nixl_agent_config(backends=["UCX"]))
agent.register_memory(buf)
descs = agent.get_xfer_descs(buf)


def publish(name, data):
    tmp = work / (name + ".tmp")
    tmp.write_bytes(data)
    tmp.rename(work / name)


def wait_for(name):
    while not (work / name).exists():
        time.sleep(0.05)
    return (work / name).read_bytes()


if role == "target":
    publish("target.meta", agent.get_agent_metadata())
    publish("target.descs", agent.get_serialized_descs(descs))
    wait_for("done")
    if op == "WRITE":
        print(f"RESULT target after WRITE data_ok={bool((buf == 9).all())}")
    sys.exit(0)

peer = agent.add_remote_agent(wait_for("target.meta"))
remote = agent.deserialize_descs(wait_for("target.descs"))
while not agent.check_remote_metadata(peer):
    time.sleep(0.05)
times = []
for i in range(4):
    handle = agent.initialize_xfer(op, descs, remote, peer)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    state = agent.transfer(handle)
    while state not in ("DONE", "ERR"):
        state = agent.check_xfer_state(handle)
    torch.cuda.synchronize()
    times.append(time.perf_counter() - t0)
    agent.release_xfer_handle(handle)
    assert state == "DONE", state
ok = bool((buf == 7).all()) if op == "READ" else None
best = min(times[1:])
print(f"RESULT {op} {mb} MB initiator dev{dev}: best {best*1000:.1f} ms = {mb/1024/best:.2f} GB/s, all times {[round(t,3) for t in times]}, data_ok={ok}")
publish("done", b"1")

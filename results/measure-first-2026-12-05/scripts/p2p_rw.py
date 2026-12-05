"""Time one raw CUDA peer copy between GPU 0 and GPU 1, choosing which GPU's engine runs it.

Usage: python p2p_rw.py <engine gpu> <src gpu> <dst gpu> <MB>

The copy is a cudaMemcpyAsync (DeviceToDevice) on a stream of <engine gpu> with peer access
enabled from that GPU. When the engine GPU is the destination, it reads the peer's memory
over PCIe (what UCX cuda_ipc get_zcopy does). When it is the source, it writes to the peer.
"""
import ctypes
import glob
import os
import sys
import time

import torch

engine, src_dev, dst_dev, mb = (int(a) for a in sys.argv[1:5])
nbytes = mb * 1024 * 1024
libs = [p for d in sys.path for p in glob.glob(os.path.join(d, "nvidia", "**", "libcudart.so*"), recursive=True)]
libs += glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libcudart*.so*"))
cudart = ctypes.CDLL(libs[0])

src = torch.full((nbytes,), 7, dtype=torch.uint8, device=f"cuda:{src_dev}")
dst = torch.zeros((nbytes,), dtype=torch.uint8, device=f"cuda:{dst_dev}")
peer = dst_dev if engine == src_dev else src_dev
can = ctypes.c_int()
cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), engine, peer)
cudart.cudaSetDevice(engine)
rc = cudart.cudaDeviceEnablePeerAccess(peer, 0)
stream = torch.cuda.Stream(device=engine)
direction = "read" if engine == dst_dev else "write"
times = []
for _ in range(4):
    torch.cuda.synchronize(src_dev)
    torch.cuda.synchronize(dst_dev)
    t0 = time.perf_counter()
    err = cudart.cudaMemcpyAsync(
        ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(src.data_ptr()), ctypes.c_size_t(nbytes), 3,
        ctypes.c_void_p(stream.cuda_stream),
    )
    assert err == 0, f"cudaMemcpyAsync error {err}"
    stream.synchronize()
    times.append(time.perf_counter() - t0)
ok = bool((dst == 7).all())
best = min(times[1:])
print(f"RESULT {direction} engine=GPU{engine} {src_dev}->{dst_dev} {mb} MB: {mb / 1024 / best:.2f} GB/s "
      f"can_access_peer={can.value} enable_peer_rc={rc} data_ok={ok} lib={os.path.basename(libs[0])}")

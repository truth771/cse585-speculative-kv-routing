"""Run the A100 microbenchmarks that supply the cost model's calibration measurements.

- ``grids`` defines every sweep and the capacity check that excludes points.

- ``context`` holds the workers of a run and keeps victim decodes active on D.

- ``sweeps`` measures decode, interference, prefill, transfer and P queueing.

- ``resume`` measures resume TTFT by route and staged-prefix retention.

- ``__main__`` runs one sweep and writes its CSV with provenance.
"""

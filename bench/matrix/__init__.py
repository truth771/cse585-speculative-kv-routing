"""Expand experiments into runs, verify their inputs, and reuse only verified results.

``bench/experiments.yaml`` names the workloads, input bundles, load points,
policies and seeds.

- ``inputs`` reads the definitions and verifies bundles and routing tables.

- ``dryplan`` plans the held-out sessions and reports coverage and handle TTLs.

- ``cells`` expands the matrix and reuses or runs each cell with ``deploy.run``.

- ``pilot`` sweeps baseline arrival rates and confirms the load points.

- ``__main__`` runs one command.
"""

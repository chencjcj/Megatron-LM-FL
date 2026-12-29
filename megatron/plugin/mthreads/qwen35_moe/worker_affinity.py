# Copyright (c) 2026, BAAI. All rights reserved.
"""Opt-in early worker CPU affinity; does not set memory policy or global state."""
import logging
import os
import re
from pathlib import Path


def expand(spec):
    result = set()
    for part in spec.strip().split(","):
        ends = part.split("-")
        result.update(range(int(ends[0]), int(ends[-1]) + 1))
    return result


def plan(buses, sysroot=Path("/sys"), allowed=None):
    allowed = set(os.sched_getaffinity(0) if allowed is None else allowed)
    if (
        len(buses) != 8
        or len(set(buses)) != 8
        or any(
            not re.fullmatch(r"[a-f0-9]{4}:[a-f0-9]{2}:[a-f0-9]{2}\.[0-7]", bus) for bus in buses
        )
    ):
        raise ValueError("Expected eight PCI addresses in local rank order")
    result = []
    used = set()
    for rank, bus in enumerate(buses):
        device = sysroot / "bus/pci/devices" / bus
        node = int((device / "numa_node").read_text())
        if node != rank // 4:
            raise RuntimeError("Unexpected S5000 PCI/NUMA ordering")
        cpus = expand((sysroot / f"devices/system/node/node{node}/cpulist").read_text()) & allowed
        cores = {}
        for cpu in sorted(cpus):
            topo = sysroot / f"devices/system/cpu/cpu{cpu}/topology"
            key = (
                (topo / "physical_package_id").read_text().strip(),
                (topo / "core_id").read_text().strip(),
            )
            cores.setdefault(key, []).append(cpu)
        groups = sorted(cores.values(), key=min)
        if len(groups) < 16 or len(groups) % 4:
            raise RuntimeError("Require at least sixteen evenly partitionable local cores")
        width = len(groups) // 4
        selected = {
            c for group in groups[(rank % 4) * width : (rank % 4 + 1) * width] for c in group
        }
        if not selected or used & selected:
            raise RuntimeError("Invalid or overlapping CPU affinity")
        used.update(selected)
        result.append((node, sorted(selected)))
    return result


def install():
    if os.environ.get("QWEN122B_CPU_AFFINITY") != "1":
        return False
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7":
        raise RuntimeError("Affinity experiment requires validated visible GPU order")
    rank = int(os.environ["LOCAL_RANK"])
    if not 0 <= rank < 8:
        raise RuntimeError("Invalid local rank")
    buses = os.environ.get("QWEN122B_PCI_DEVICES", "").lower().split(",")
    node, cpus = plan(buses)[rank]
    os.sched_setaffinity(0, cpus)
    if set(os.sched_getaffinity(0)) != set(cpus):
        raise RuntimeError("CPU affinity was not applied")
    logging.getLogger(__name__).info("Local rank %d: NUMA %d, CPUs %s", rank, node, cpus)
    return True

# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side CPU KV offloading with DCP: what is stored, and where a host hit ends.

Every test runs vLLM's ``Scheduler`` with ``NeuronOffloadingConnector`` and the real
host manager (``SchedulerRig``). The fake layout has Ergo's ratios: a global group
whose logical block spans 32 tokens (4 per rank x DCP 8; 256 on Ergo) and three
sliding groups of 4-token blocks (2 in the FP8 layout) with a 64-token window.

    pytest test/unit/vllm/test_offloading_dcp_scheduler.py
"""

import pytest
from offloading_dcp_utils import (  # noqa: F401  (no_device_sync is an autouse fixture)
    Geometry,
    SchedulerRig,
    no_device_sync,
)

ALIGN = 32  # tokens of one logical block of the global group = DCP x block per rank
LAYOUTS = [pytest.param(False, id="bf16"), pytest.param(True, id="fp8-carrier")]


@pytest.fixture(params=LAYOUTS)
def geometry(request):
    return Geometry(fp8=request.param)


def prompt(seed: int, length: int) -> list[int]:
    base = 1000 * (seed + 1)
    return list(range(base, base + length))


def test_group_spans_match_the_layout(geometry):
    rig = SchedulerRig(geometry)
    configs = rig.offloading.config.kv_group_configs
    sliding = geometry.sliding_block
    assert [c.tokens_per_chunk for c in configs] == [ALIGN, sliding, sliding, sliding]
    assert [c.sliding_window_size_in_chunks for c in configs] == [
        None,
        geometry.window_chunks,
        geometry.window_chunks,
        geometry.window_chunks,
    ]
    assert rig.scheduler_block_size == ALIGN
    assert rig.hash_block_size == sliding


def test_store_masks_do_not_scale_unsharded_sliding_groups_by_dcp(geometry):
    """A sliding group that DCP does not shard stores its window at ``aligned / block``, not ``aligned / (block x dcp)``."""
    rig = SchedulerRig(geometry)
    assert rig.offloading.config.dcp_world_size == 1
    sliding = geometry.sliding_block
    request = rig.serve(prompt(0, 288))
    stored = rig.stored_by_group(request)
    # The last aligned boundary the request can reuse is aligned(287) = 256 tokens.
    boundary = 256 // sliding
    window = geometry.window_chunks
    assert stored[0] == list(range(9))
    for group in (1, 2, 3):
        assert set(range(boundary - window, boundary)) <= set(stored[group])
        # No chunk before that window, and none past the final tail at 288 tokens.
        assert min(stored[group]) == boundary - window
        assert max(stored[group]) < 288 // sliding


def test_upstream_scaling_of_the_mask_loses_every_sliding_window(geometry):
    """With the DCP size left at 8, the tail lands at block 8 - 1 and no host hit survives (upstream behaviour)."""
    rig = SchedulerRig(geometry)
    config = rig.offloading.config
    rig.offloading.config = config._replace(dcp_world_size=8)
    request = rig.serve(prompt(0, 288))
    stored = rig.stored_by_group(request)
    window = geometry.window_chunks
    boundary = 256 // geometry.sliding_block
    # Two blocks around block aligned / (block x dcp) instead of the window.
    assert len(stored[1]) < window
    assert max(stored[1]) < boundary - window
    rig.evict_hbm()
    replay = rig.serve(prompt(0, 288))
    assert rig.lookups_of(replay) == [(replay.request_id, 0, 0, False)]

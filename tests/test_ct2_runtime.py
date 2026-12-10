from multiprocessing import get_all_start_methods

import pytest

from tsa.eval.ct2 import runtime

CPU_START = "fork" if "fork" in get_all_start_methods() else "spawn"  # Windows has no fork


def test_cpu_is_int8_with_the_requested_workers_and_fork_where_available():
    assert runtime("cpu", 12) == ("int8", "int8", 12, CPU_START)


def test_cuda_is_float16_one_spawned_worker_per_gpu():
    assert runtime("cuda", 12, n_gpus=2) == ("float16", "float16", 2, "spawn")


def test_cuda_without_a_gpu_fails_loudly():
    with pytest.raises(RuntimeError):
        runtime("cuda", 4, n_gpus=0)


def test_compute_overrides_the_default_precision_on_both_devices():
    assert runtime("cuda", 4, n_gpus=2, compute="int8_float16") == ("int8_float16", "int8_float16", 2, "spawn")
    assert runtime("cpu", 3, compute="float32") == ("float32", "float32", 3, CPU_START)

from subprocess import CompletedProcess

import pytest

from worker.resources import GpuResourceError, query_gpu_free_memory_mib


def test_reads_free_memory_for_selected_gpu():
    seen = []

    def runner(command, **kwargs):
        seen.append((command, kwargs))
        return CompletedProcess(command, 0, "6144\n", "")

    assert query_gpu_free_memory_mib(1, runner=runner) == 6144
    assert seen[0][0][1] == "--id=1"


@pytest.mark.parametrize("stdout", ["", "unknown", "-1", "1024\n2048\n"])
def test_rejects_invalid_gpu_telemetry(stdout):
    def runner(command, **kwargs):
        return CompletedProcess(command, 0, stdout, "")

    with pytest.raises(GpuResourceError):
        query_gpu_free_memory_mib(runner=runner)


def test_gpu_probe_wraps_missing_binary():
    import subprocess

    def runner(command, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    with pytest.raises(GpuResourceError):
        query_gpu_free_memory_mib(runner=runner)


def test_rejects_negative_gpu_index():
    with pytest.raises(ValueError):
        query_gpu_free_memory_mib(-1)

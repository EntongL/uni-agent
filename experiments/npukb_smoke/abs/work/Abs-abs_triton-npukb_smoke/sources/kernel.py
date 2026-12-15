import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver


def _num_cores() -> int:
    props = driver.active.utils.get_device_properties(torch.npu.current_device())
    return int(props["num_aicore"])


@triton.jit
def abs_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        val = tl.load(x_ptr + offs, mask=mask, other=0)
        tl.store(y_ptr + offs, tl.abs(val), mask=mask)


def run(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return y
    abs_kernel[(_num_cores(),)](x, y, n, BLOCK=1024)
    return y

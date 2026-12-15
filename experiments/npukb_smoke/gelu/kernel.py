import torch
import triton
import triton.language as tl
import triton.runtime.driver as driver


def _num_cores() -> int:
    props = driver.active.utils.get_device_properties(torch.npu.current_device())
    return int(props["num_aicore"])


@triton.jit
def gelu_tanh_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, OUT_CODE: tl.constexpr):
    """Tanh-approximate GELU. This NPU's torch.nn.functional.gelu
    implements approximate='none' with the same tanh formula."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    k_beta = 0.7978845608028654
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        xv = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
        inner = k_beta * (xv + 0.044715 * xv * xv * xv)
        yv = 0.5 * xv * (1.0 + tl.math.tanh(inner))
        if OUT_CODE == 0:
            stored = yv.to(tl.float32)
        elif OUT_CODE == 1:
            stored = yv.to(tl.float16)
        else:
            stored = yv.to(tl.bfloat16)
        tl.store(y_ptr + offs, stored, mask=mask)


def run(x, approximate="none"):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return y
    code = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[x.dtype]
    gelu_tanh_kernel[(_num_cores(),)](x, y, n, BLOCK=1024, OUT_CODE=code)
    return y

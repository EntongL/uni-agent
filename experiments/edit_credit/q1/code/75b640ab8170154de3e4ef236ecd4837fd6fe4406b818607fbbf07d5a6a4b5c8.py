import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_partial_sum_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for offset in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        # GELU (tanh approximation, PyTorch default):
        # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        k = 0.7978845608028654  # sqrt(2/pi)
        y = 0.5 * x * (1.0 + tl.math.tanh(k * (x + 0.044715 * x * x * x)))
        acc += y
    tl.atomic_add(out_ptr, tl.sum(acc))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numel = x.numel()
        out = torch.zeros((), device=x.device, dtype=torch.float32)
        BLOCK = 1024
        _gelu_partial_sum_kernel[(256,)](
            x, out, numel, BLOCK=BLOCK, num_warps=4
        )
        return out

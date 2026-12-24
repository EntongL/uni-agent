import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, N, M, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * (N * M)
    acc = tl.zeros((), dtype=tl.int1)
    for j in tl.range(0, N):
        offs = j * M + tl.arange(0, BLOCK_SIZE)
        mask = tl.arange(0, BLOCK_SIZE) < M
        val = tl.load(x_row + offs, mask=mask, other=0.0)
        e = tl.erf(val)
        acc = acc | tl.max(e != 0, axis=0)
    tl.store(out_ptr + row, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, M = x.shape
        x = x.contiguous()
        out = torch.empty(B, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(M)
        _erf_any_kernel[(B,)](x, out, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out

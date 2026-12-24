import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, B, N, M, BLOCK_SIZE: tl.constexpr):
    # x: [B, N, M]; out: [B, M]; reduce over N (dim=1)
    pid = tl.program_id(0)  # over B * M
    b = pid // M
    m = pid % M
    base = x_ptr + b * (N * M) + m
    acc = tl.zeros((), dtype=tl.int1)
    for j0 in tl.range(0, N, BLOCK_SIZE):
        offs = (j0 + tl.arange(0, BLOCK_SIZE)) * M
        mask = (j0 + tl.arange(0, BLOCK_SIZE)) < N
        val = tl.load(base + offs, mask=mask, other=0.0)
        e = tl.erf(val)
        acc = acc | tl.max(e != 0, axis=0)
    tl.store(out_ptr + b * M + m, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, M = x.shape
        x = x.contiguous()
        out = torch.empty(B, M, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = min(128, triton.next_power_of_2(N))
        _erf_any_kernel[(B * M,)](x, out, B, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out

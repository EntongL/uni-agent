import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # x shape: [B, N, M]; flip along dim 1 (N)
    # out[b, n, m] = softplus(x[b, N-1-n, m])
    pid = tl.program_id(0)
    # each program handles one (b, m) column over all n
    total = tl.num_programs(0)
    for idx in range(pid, N * M, total):
        b = idx // M
        m = idx % M
        n = N - 1 - (idx // M)  # not used; we process per (b,m)
    # Simpler: grid over (b, m) pairs
    b = tl.program_id(0) // M
    m = tl.program_id(0) % M
    offs_n = tl.arange(0, BLOCK)
    mask = offs_n < N
    x = tl.load(x_ptr + (b * N + (N - 1 - offs_n)) * M + m, mask=mask, other=0.0)
    y = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + (b * N + offs_n) * M + m, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, M = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        grid = (B * M,)
        _softplus_flip_kernel[grid](x, out, N, M, BLOCK=BLOCK)
        return out

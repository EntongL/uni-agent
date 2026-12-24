import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr,
                    B, C, N,
                    BLOCK_SIZE: tl.constexpr):
    """
    x has shape (B, C, N). Compute erf(x) elementwise, then torch.any along dim=1.
    erf is monotonic and sign-preserving, so erf(x) > 0  <=>  x > 0.
    out[b, c] = (any over n of x[b, c, n] > 0)
    Each program handles one (b, c) output element, looping over the N axis.
    """
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c) * N
    acc = tl.zeros((), dtype=tl.int32)

    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        val = tl.load(x_ptr + base + idx, mask=mask)
        pos = (val > 0).to(tl.int32)
        acc = acc + tl.max(pos, 0)

    result = (acc > 0).to(tl.int8)
    tl.store(out_ptr + b * C + c, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, N = x.shape
        out = torch.empty((B, C), dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 128
        if N <= BLOCK_SIZE:
            BLOCK_SIZE = triton.next_power_of_2(max(N, 1))

        grid = (B, C)
        _erf_any_kernel[grid](x, out, B, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out

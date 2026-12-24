import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    N, C, L, M,
    BLOCK_L: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    # output position m in [0, M)
    m = tl.program_id(2)
    # input range for this output bin
    in_start = (m * L) // M
    in_end = ((m + 1) * L) // M
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    count = 0
    for l0 in range(in_start, in_end, BLOCK_L):
        offs = l0 + tl.arange(0, BLOCK_L)
        mask = offs < in_end
        vals = tl.load(x_ptr + (n * C + c) * L + offs, mask=mask, other=0.0)
        acc += vals
        count += tl.sum(tl.where(mask, 1, 0).to(tl.float32))
    out = tl.sum(acc) / count
    tl.store(out_ptr + (n * C + c) * M + m, out)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, L = x.shape
        M = self.output_size
        out = torch.empty((N, C, M), dtype=x.dtype, device=x.device)
        BLOCK_L = 128
        grid = (N, C, M)
        _adaptive_avg_pool1d_kernel[grid](
            x, out, N, C, L, M,
            BLOCK_L=BLOCK_L,
        )
        return out

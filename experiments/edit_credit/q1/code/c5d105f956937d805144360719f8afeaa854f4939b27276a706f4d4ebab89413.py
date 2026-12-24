import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    C, L, M, n0,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid % M
    c = (pid // M) % C
    n = pid // (M * C) + n0
    in_start = (m * L) // M
    in_end = ((m + 1) * L) // M
    count = (in_end - in_start).to(tl.float32)
    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    for l0 in range(in_start, in_end, BLOCK_L):
        offs = l0 + tl.arange(0, BLOCK_L)
        mask = offs < in_end
        vals = tl.load(x_ptr + (n * C + c) * L + offs, mask=mask, other=0.0)
        acc += vals
    out = tl.sum(acc) / count
    tl.store(out_ptr + (n * C + c) * M + m, out.to(out_ptr.dtype.element_ty))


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
        cm = C * M
        # chunk over N so each launch grid <= 65535
        n_per_chunk = max(1, 65535 // cm)
        for n0 in range(0, N, n_per_chunk):
            n1 = min(n0 + n_per_chunk, N)
            grid = ((n1 - n0) * cm,)
            _adaptive_avg_pool1d_kernel[grid](
                x, out, C, L, M, n0,
                BLOCK_L=BLOCK_L,
            )
        return out

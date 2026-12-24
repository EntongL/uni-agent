import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avg_pool1d_kernel(
    x_ptr, out_ptr,
    N, C, L, M,
    M_PER_PROG: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    ncm = pid // M_PER_PROG
    m0 = (pid % M_PER_PROG) * M_PER_PROG
    c = ncm % C
    n = ncm // C
    for mi in tl.range(0, M_PER_PROG):
        m = m0 + mi
        if m < M:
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
        # choose M_PER_PROG so total programs <= 65535
        total_nc = N * C
        m_per_prog = 1
        while total_nc * ((M + m_per_prog - 1) // m_per_prog) > 65535:
            m_per_prog += 1
        grid = (total_nc * ((M + m_per_prog - 1) // m_per_prog),)
        _adaptive_avg_pool1d_kernel[grid](
            x, out, N, C, L, M,
            M_PER_PROG=m_per_prog,
            BLOCK_L=BLOCK_L,
        )
        return out

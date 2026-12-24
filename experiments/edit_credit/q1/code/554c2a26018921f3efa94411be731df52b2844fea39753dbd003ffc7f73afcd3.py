import torch
import triton
import triton.language as tl


@triton.jit
def _log_logsumexp_kernel(x_ptr, out_ptr,
                          M, N,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    m_i = tl.full((), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(base + offs, mask=mask)
        x = x.to(tl.float32)
        m_new = tl.maximum(m_i, tl.max(x, 0))
        # stable update
        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m_i = m_new
    logsumexp = m_i + tl.log(l_i)
    out_val = tl.log(logsumexp)
    tl.store(out_ptr + row, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        _log_logsumexp_kernel[(M,)](x, out, M, N, BLOCK_N=triton.next_power_of_2(N))
        return out

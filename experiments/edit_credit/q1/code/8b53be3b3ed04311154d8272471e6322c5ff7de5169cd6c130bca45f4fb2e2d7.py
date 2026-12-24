import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_log_kernel(x_ptr, out_ptr,
                          n_rows, DIM,
                          BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * DIM
    # online max / sumexp
    m = float('-inf')
    l = 0.0
    for start in tl.range(0, DIM, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < DIM
        x = tl.load(base + offs, mask=mask)
        x = tl.where(mask, x, float('-inf'))
        block_max = tl.max(x)
        new_m = tl.maximum(m, block_max)
        # rescale
        l = l * tl.exp(m - new_m) + tl.sum(tl.exp(x - new_m))
        m = new_m
    lse = m + tl.log(l)
    out_val = tl.log(lse)
    tl.store(out_ptr + row, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        DIM = self.dim
        # reduce along self.dim; here dim=1, x shape (n_rows, DIM)
        n_rows = x.shape[0]
        out = torch.empty((n_rows,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = min(triton.next_power_of_2(DIM), 1024)
        _logsumexp_log_kernel[(n_rows,)](x, out, n_rows, DIM, BLOCK_SIZE=BLOCK_SIZE)
        return out

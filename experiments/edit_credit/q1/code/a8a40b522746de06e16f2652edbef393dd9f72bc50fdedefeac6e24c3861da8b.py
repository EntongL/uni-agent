import torch
import triton
import triton.language as tl


@triton.jit
def _cos_cumsum_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    carry = 0.0
    offs_m = tl.arange(0, BLOCK_M)
    for start in tl.range(0, M, BLOCK_M):
        mask = (start + offs_m) < M
        idx = (start + offs_m) * N + col
        vals = tl.load(x_ptr + idx, mask=mask, other=0.0)
        c = tl.cos(vals)
        c = tl.where(mask, c, 0.0)
        within = tl.cumsum(c, axis=0)
        res = within + carry
        tl.store(out_ptr + idx, res, mask=mask)
        carry = carry + tl.sum(c, axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        orig_ndim = x.ndim
        if x.ndim == 1:
            M = x.shape[0]
            N = 1
            x2 = x.reshape(M, 1)
        else:
            M = x.shape[0]
            N = x.shape[1]
            x2 = x
        out = torch.empty_like(x2)
        BLOCK_M = 128
        _cos_cumsum_kernel[(N,)](x2, out, M, N, BLOCK_M=BLOCK_M)
        if orig_ndim == 1:
            return out.reshape(M)
        return out

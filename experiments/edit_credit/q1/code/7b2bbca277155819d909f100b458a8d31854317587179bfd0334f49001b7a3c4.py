import torch
import triton
import triton.language as tl


@triton.jit
def _diag_mean_kernel(X, OUT, N, D,
                      BLOCK_SIZE: tl.constexpr):
    # Single program reduces the main diagonal x[i, i] for i in [0, D).
    # Contiguous 2D flat index of element (i, i) is i * N + i.
    ssum = 0.0
    scnt = 0.0
    for start in tl.range(0, D, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        ptrs = X + offs * N + offs
        vals = tl.load(ptrs, mask=mask, other=0.0)
        ssum += tl.sum(vals.to(tl.float32))
        scnt += tl.sum(mask.to(tl.float32))

    mean = ssum / scnt
    tl.store(OUT + 0, mean.to(OUT.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1] if x.dim() > 1 else x.shape[0]
        D = M if M < N else N
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        _diag_mean_kernel[(1,)](x, out, N, D, BLOCK_SIZE=BLOCK_SIZE)
        return out

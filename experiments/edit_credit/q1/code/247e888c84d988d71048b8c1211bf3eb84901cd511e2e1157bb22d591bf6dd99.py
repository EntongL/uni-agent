import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, K,
                        BLOCK_IN: tl.constexpr):
    # x: (B, I, K) contiguous, cumsum along last dim (K) then mish.
    # Grid = number of rows; each program handles one K-row, tiling in K.
    pid = tl.program_id(0)
    row_base = pid * K
    for j0 in range(0, K, BLOCK_IN):
        offs = row_base + j0 + tl.arange(0, BLOCK_IN)
        x = tl.load(X + offs).to(tl.float32)
        c = tl.cumsum(x, axis=0)
        out = c * tl.sigmoid(c)
        tl.store(Out + offs, out.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        K = x.shape[-1]
        N = x.numel() // K
        _cumsum_mish_kernel[(N,)](x, out, K, BLOCK_IN=64)
        return out

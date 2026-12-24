import torch
import triton
import triton.language as tl


@triton.jit
def isneginf_diag_kernel(X, OUT, K, BLOCK_SIZE: tl.constexpr):
    # x is 2D [K, K]; out is 1D [K]; out[i] = (x[i, i] == -inf)
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    xptr = X + offs * (K + 1)  # diagonal element x[offs, offs]
    x = tl.load(xptr, mask=mask)
    res = (x == float("-inf")).to(tl.int8)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.tensor(torch.full(tensor_shape, float("-inf"))))

    def forward(self, x):
        x = x.contiguous()
        K = x.shape[0]
        out = torch.empty((K,), dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(K, BLOCK_SIZE),)
        isneginf_diag_kernel[grid](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out

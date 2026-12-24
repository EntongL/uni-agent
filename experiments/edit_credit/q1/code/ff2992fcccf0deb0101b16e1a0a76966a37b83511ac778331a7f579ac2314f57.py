import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    X,            # pointer to input [N, D]
    W,            # pointer to RMSNorm weight [D]
    OUT,          # pointer to output [N, D]
    eps,
    D,
    BLOCK_SIZE,   # >= D, next_pow2
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    base = X + row * D
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # ReLU

    # sum of squares in fp32
    ms = tl.sum(x.to(tl.float32) * x.to(tl.float32), axis=0) / D
    inv_rms = 1.0 / tl.sqrt(ms + eps)

    w = tl.load(W + offs, mask=mask, other=0.0)
    out = (x.to(tl.float32) * inv_rms * w.to(tl.float32)).to(OUT.dtype.element_ty)

    obase = OUT + row * D
    tl.store(obase + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embedding_dim, dtype=torch.float32))
        self._weight_fp32 = None

    def _get_weight(self, device):
        if self._weight_fp32 is None or self._weight_fp32.device != device:
            self._weight_fp32 = self.weight.to(torch.float32)
        return self._weight_fp32

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1, self.embedding_dim)
        N, D = x2.shape
        x2c = x2.contiguous()
        out = torch.empty_like(x2c)
        BLOCK_SIZE = triton.next_power_of_2(D)
        grid = (N,)
        w32 = self.weight.to(torch.float32)
        _relu_rmsnorm_kernel[grid](x2c, w32, out, self.eps, D, BLOCK_SIZE)
        return out.reshape(orig_shape)

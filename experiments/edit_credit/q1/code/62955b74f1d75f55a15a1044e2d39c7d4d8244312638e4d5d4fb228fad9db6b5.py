import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps,
    ROWS,
    COLS: tl.constexpr,
):
    """Fused ReLU + RMSNorm. Each program handles one row."""
    row = tl.program_id(0)
    x_base = x_ptr + row * COLS
    out_base = out_ptr + row * COLS

    # Load full row, apply ReLU
    offs = tl.arange(0, COLS)
    x = tl.load(x_base + offs)
    x = tl.maximum(x, 0.0)

    # RMSNorm: y = x / sqrt(mean(x^2) + eps) * w
    ms = tl.sum(x * x) / COLS
    inv_rms = tl.rsqrt(ms + eps)
    w = tl.load(w_ptr + offs)
    y = x * inv_rms * w

    tl.store(out_base + offs, y)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim, eps=1e-6):
        super().__init__()
        self.rms_norm = nn.RMSNorm(embedding_dim, eps)
        self._embedding_dim = embedding_dim
        self._eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        rows, cols = x.shape
        w = self.rms_norm.weight
        _relu_rmsnorm_kernel[(rows,)](
            x, w, out,
            self._eps,
            rows, cols,
            num_warps=1,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernel implementing a Gated Linear Unit (GLU) split along a given
# feature dimension (dim == 1 for the 2D reference input of shape [B, F]).
#
#   out[..., k] = x[..., k] * sigmoid(x[..., k + H])
#
# where H = F // 2 is the number of elements in each half.  This matches the
# semantics of torch.nn.GLU(dim=1) / aten::glu for the reference operator.
#
# Each program processes a contiguous tile of `K` rows (one row = one
# [B, F] line).  The grid is fixed at 256 programs (as suggested for elementwise
# work) and the programs round-robin over the row tiles via tl.program_id.
# ---------------------------------------------------------------------------
@triton.jit
def _glu_dim1_kernel(X, Out, B, F, H,
                     BLOCK_F: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)

    k0 = pid * BLOCK_K
    # 2D input is row-major contiguous: [B, F] with F the fastest dim.
    x = X + k0 * F + tl.arange(0, BLOCK_F)

    offs_k = tl.arange(0, BLOCK_K)[:, None]
    offs_f = tl.arange(0, BLOCK_F)[None, :]

    # Left half x[..., k] and right half x[..., k + H].
    off_left = (k0 + offs_k) * F + offs_f
    off_right = (k0 + offs_k) * F + offs_f + H

    x_left = tl.load(x + off_left)
    x_right = tl.load(x + off_right)

    gate = tl.sigmoid(x_right)
    out = x_left * gate

    out_ptr = Out + (k0 + offs_k) * H + offs_f
    tl.store(out_ptr, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        # Keep the reference parameter layout so the module is a faithful stand-in.
        self.glu = nn.GLU(dim=1)
        self.params = nn.ParameterDict(
            {
                "weight": nn.Parameter(torch.randn(in_features, out_features)),
                "bias": nn.Parameter(torch.randn(bias_shape)),
            }
        )

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        H = F // 2

        BLOCK_F = F  # F is even and small enough to fit a single block tile.
        # Fixed grid of 256 programs (per the elementwise guidance), each
        # handling a BLOCK_K-row tile.  Guard BLOCK_K so the grid stays sane.
        BLOCK_K = max(1, (B + 255) // 256)

        out = torch.empty((B, H), device=x.device, dtype=x.dtype)

        grid = (256,)
        _glu_dim1_kernel[grid](x, out, B, F, H,
                               BLOCK_F=BLOCK_F, BLOCK_K=BLOCK_K)
        return out

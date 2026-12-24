import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(
    x_ptr,
    y_ptr,
    threshold,
    W, H, D2,
    BN: tl.constexpr,
    BD2: tl.constexpr,
    BW: tl.constexpr,
    BH: tl.constexpr,
):
    """gt-then-rot90(dims=(1,2), k=1); one output element per program.

    out[n, j, k, l] = (x[n, k, W-1-j, l] > threshold)
    """
    n = tl.program_id(0)
    jj = tl.program_id(1)
    kk = tl.program_id(2)
    ll = tl.program_id(3)

    j = jj * BD2 + tl.arange(0, BD2)
    k = kk * BW + tl.arange(0, BW)
    l = ll * BH + tl.arange(0, BH)
    i = n * BN + tl.arange(0, BN)

    x_i = i[:, None, None, None]
    x_k = k[None, :, None, None]
    x_j = (W - 1 - j)[None, None, :, None]
    x_l = l[None, None, None, :]

    src = (((x_i * D2 + x_k) * W + x_j) * H + x_l)
    val = tl.load(x_ptr + src)
    out = val > threshold

    dst = (((x_i * D2 + j[None, :, None, None]) * W + k[None, None, :, None]) * H + x_l)
    tl.store(y_ptr + dst, out)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        N, D2, W, H = x.shape
        y = torch.empty(N, D2, W, H, dtype=torch.bool, device=x.device)
        grid = (N, D2, W, H)
        _gt_rot90_kernel[grid](x, y, threshold, W, H, D2,
                               BN=1, BD2=1, BW=1, BH=1)
        return y

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps,
                    N, C, H, W,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)  # one program per output element (b, 1, h, w)
    # decode (b, 1, h, w)
    HW = H * W
    w_idx = pid % W
    h_idx = (pid // W) % H
    b_idx = (pid // W) // H
    base = b_idx * C * HW + h_idx * W + w_idx
    acc = 1.0
    for c in tl.static_range(C):
        # load the (H*W) column for this (b, c, h, w)
        col = base + c * HW
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        x = tl.load(x_ptr + col + offs, mask=mask)
        m1 = tl.sum(x, 0)
        m2 = tl.sum(x * x, 0)
        n = HW
        mean = m1 / n
        var = m2 / n - mean * mean
        var = tl.maximum(var, 0.0)
        inv_std = 1.0 / tl.sqrt(var + eps)
        wv = tl.load(w_ptr + c)
        bv = tl.load(b_ptr + c)
        y = x * inv_std * wv + bv
        y = tl.where(mask, y, 1.0)
        acc = acc * tl.prod(y, 0)
    tl.store(out_ptr + pid, acc)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        _bn_prod_kernel[(N * H * W,)](
            x, self.weight, self.bias, out, self.eps,
            N, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

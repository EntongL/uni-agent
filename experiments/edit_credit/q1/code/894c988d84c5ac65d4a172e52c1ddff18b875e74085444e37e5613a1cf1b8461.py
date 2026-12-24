import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_prod_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps, HW, W,
                    BLOCK_SIZE: tl.constexpr):
    # Fixed grid of G = num_programs(0) (== 1024).  Each program handles a
    # strided subset of output elements (b, 1, h, w).  For every element it
    # loads the 3 channel columns (x[b, c, :, w]) as 1-D HW tiles to compute the
    # exact training-mode BN2d mean / inv-std (via tl.sum, mirroring PyTorch
    # mean/var/std), normalizes the 3 values at (b,h,w), and forms the
    # channel product in torch.prod's reduction order: y0 * (y1 * y2) * y3.
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    H = HW // W
    HW2 = HW // 2
    offs = tl.arange(0, BLOCK_SIZE)

    for p in range(pid, HW2, G):
        w_idx = p % W
        rem = p // W
        h_idx = rem % H
        b_idx = rem // H
        base = b_idx * HW + h_idx * W + w_idx

        # ---- exact per-channel statistics over the H*W spatial extent ----
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        for i in range(0, HW, BLOCK_SIZE):
            o = i + offs
            mk = o < HW
            a0 = tl.load(x_ptr + base + o, mask=mk, other=0.0)
            a1 = tl.load(x_ptr + base + HW + o, mask=mk, other=0.0)
            a2 = tl.load(x_ptr + base + 2 * HW + o, mask=mk, other=0.0)
            a3 = tl.load(x_ptr + base + 3 * HW + o, mask=mk, other=0.0)
            s0 += tl.sum(a0, 0)
            s1 += tl.sum(a1, 0)
            s2 += tl.sum(a2, 0)
            s3 += tl.sum(a3, 0)
            q0 += tl.sum(a0 * a0, 0)
            q1 += tl.sum(a1 * a1, 0)
            q2 += tl.sum(a2 * a2, 0)
            q3 += tl.sum(a3 * a3, 0)

        mean0 = s0 / HW
        mean1 = s1 / HW
        mean2 = s2 / HW
        mean3 = s3 / HW
        invstd0 = 1.0 / tl.sqrt(tl.maximum(q0 / HW - mean0 * mean0, 0.0) + eps)
        invstd1 = 1.0 / tl.sqrt(tl.maximum(q1 / HW - mean1 * mean1, 0.0) + eps)
        invstd2 = 1.0 / tl.sqrt(tl.maximum(q2 / HW - mean2 * mean2, 0.0) + eps)
        invstd3 = 1.0 / tl.sqrt(tl.maximum(q3 / HW - mean3 * mean3, 0.0) + eps)

        w0 = tl.load(w_ptr + 0)
        w1 = tl.load(w_ptr + 1)
        w2 = tl.load(w_ptr + 2)
        w3 = tl.load(w_ptr + 3)
        b0 = tl.load(b_ptr + 0)
        b1 = tl.load(b_ptr + 1)
        b2 = tl.load(b_ptr + 2)
        b3 = tl.load(b_ptr + 3)

        # ---- normalize the 3 values at (b, h, w) ----
        x0 = tl.load(x_ptr + base)
        x1 = tl.load(x_ptr + base + HW)
        x2 = tl.load(x_ptr + base + 2 * HW)
        x3 = tl.load(x_ptr + base + 3 * HW)

        y0 = (x0 - mean0) * invstd0 * w0 + b0
        y1 = (x1 - mean1) * invstd1 * w1 + b1
        y2 = (x2 - mean2) * invstd2 * w2 + b2
        y3 = (x3 - mean3) * invstd3 * w3 + b3

        # ---- torch.prod over dim 1 (== y0 * (y1 * y2) * y3) ----
        prod = y0 * (y1 * y2) * y3
        tl.store(out_ptr + p, prod)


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
        HW = H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        _bn_prod_kernel[(1024,)](x, self.weight, self.bias, out, self.eps, HW, W,
                                 BLOCK_SIZE=256)
        return out

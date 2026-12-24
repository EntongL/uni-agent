import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    mean_ptr,
    invstd_ptr,
    out_ptr,
    B, C, H, W,
    K, S,
    OH, OW,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    ohv = tl.arange(0, BLOCK_H)
    owv = tl.arange(0, BLOCK_W)

    for idx in range(pid, B * C * OH * OW, nprog):
        b = idx // (C * OH * OW)
        rem = idx % (C * OH * OW)
        c = rem // (OH * OW)
        rem2 = rem % (OH * OW)
        oh = rem2 // OW
        ow = rem2 % OW

        # BatchNorm2d train-mode statistics (batch + spatial), precomputed.
        mean = tl.load(mean_ptr + c)
        inv_std = tl.load(invstd_ptr + c)
        w = tl.load(weight_ptr + c)
        bpar = tl.load(bias_ptr + c)

        # BatchNorm2d: y = (x - mean) * inv_std * weight + bias
        # Build every pointer as a pure 2D tile (row[:,None]*W + col[None,:])
        # so the load form is the canonical, safe one on the target backend.
        y = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
        for kh in tl.range(K):
            for kw in tl.range(K):
                row = (b * C + c) * H + oh * S + kh + ohv
                col = ow * S + kw + owv
                mask = (row < H)[:, None] & (col < W)[None, :]
                ptr = x_ptr + row[:, None] * W + col[None, :]
                xv = tl.load(ptr, mask=mask, other=0.0)
                yv = (xv - mean) * inv_std * w + bpar
                y += tl.where(mask, yv, 0.0)

        # AvgPool2d: average over the K x K window.
        y = y / (K * K)

        # Store output tile (pure 2D tile pointer).
        orow = (b * C + c) * OH + oh + ohv
        ocol = ow + owv
        optr = out_ptr + orow[:, None] * OW + ocol[None, :]
        tl.store(optr, y)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size
        S = self.stride
        OH = (H - K) // S + 1
        OW = (W - K) // S + 1

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        bn = self.batch_norm
        eps = bn.eps
        weight = bn.weight
        bias = bn.bias

        # BatchNorm2d train-mode batch statistics (batch + spatial, unbiased
        # variance). Computed with a numerically stable reduction so the
        # per-channel mean / inv_std are NaN-free and match the reference.
        mean = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=True)
        inv_std = torch.rsqrt(var + eps)

        # Fused BatchNorm2d + AvgPool2d operator in Triton.
        BLOCK_H = max(1, triton.next_power_of_2(H))
        BLOCK_W = max(1, triton.next_power_of_2(W))
        _bn_avgpool_kernel[(256,)](
            x, weight, bias, mean, inv_std, out,
            B, C, H, W, K, S, OH, OW,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out

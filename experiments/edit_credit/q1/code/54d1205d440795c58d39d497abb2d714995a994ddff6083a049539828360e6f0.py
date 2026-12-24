import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_mean_var_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        N, C, HW, eps,
                        BLOCK_SIZE: tl.constexpr):
    # Grid = (C,). Each program handles one channel c and loops over all N.
    # num_groups == num_channels == C  =>  group size = HW spatial positions.
    c = tl.program_id(0).to(tl.int64)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)

    for n in tl.range(0, N):
        base = (n * C + c) * HW
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x) / HW
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc) / HW
        rstd = 1.0 / tl.sqrt(var + eps)

        y = xc * rstd * w + b
        tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.eps = eps
        self.num_features = num_features
        self.register_buffer("gn_weight", torch.ones(num_features))
        self.register_buffer("gn_bias", torch.zeros(num_features))
        if not affine:
            self.gn_weight = None
            self.gn_bias = None

    def forward(self, x):
        if x.dim() != 4:
            return torch.nn.functional.group_norm(x, self.num_features,
                                                  eps=self.eps)
        N, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)

        # Next power of two >= HW, computed without a host-side loop.
        BLOCK_SIZE = max(16, 1 << (HW - 1).bit_length())

        _gn_mean_var_kernel[(C,)](
            x2, self.gn_weight, self.gn_bias, out,
            N, C, HW, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out

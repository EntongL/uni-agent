import torch
import triton
import triton.language as tl


@triton.jit
def _mean_mul_kernel(X, OUT, multiplier,
                     N, D, H, W,
                     dw_stride):
    pid = tl.program_id(0)
    # pid maps to output flat index in (N, 1, H, W) -> N*H*W elements
    w = pid % W
    hw_idx = pid // W
    h = hw_idx % H
    n = hw_idx // H

    # x contiguous (N, D, H, W): offset(n,d,h,w) = ((n*D + d)*H + h)*W + w
    # = n*(D*H*W) + d*(H*W) + h*W + w
    base_offset = n * (D * H * W) + h * W + w
    # stride in d dimension = H*W

    total = tl.zeros((), dtype=X.dtype.element_ty)
    for d in tl.range(D):
        val = tl.load(X + base_offset + d * dw_stride)
        total += val
    mean_val = total / D.to(X.dtype.element_ty)
    result = mean_val * multiplier

    # out shape (N, 1, H, W): offset = n*H*W + h*W + w
    out_offset = n * H * W + h * W + w
    tl.store(OUT + out_offset, result)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x):
        x = x.contiguous()
        N, D, H, W = x.shape
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        total_elements = N * H * W
        dw_stride = H * W
        _mean_mul_kernel[(total_elements,)](x, out, self.multiplier,
                                            N, D, H, W, dw_stride)
        return out

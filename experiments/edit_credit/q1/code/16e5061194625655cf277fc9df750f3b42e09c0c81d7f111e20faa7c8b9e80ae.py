import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    x_ptr, out_ptr,
    C, H, W,
    KH, KW,
    Hout, Wout,
    LRELU_SLOPE,
):
    # Scalar per-element kernel (no tl.arange -> no vector/coreDim blowup).
    pid = tl.program_id(0)
    rows_per_c = Hout * Wout
    c_elems = C * Hout * Wout
    b = pid // c_elems
    rem = pid % c_elems
    c = rem // rows_per_c
    r = rem % rows_per_c
    oh = r // Wout
    ow = r % Wout

    x_base = x_ptr + (b * C + c) * H * W
    base = tl.full((), float('-inf'), tl.float32)
    for kh in tl.range(KH):
        for kw in tl.range(KW):
            base = tl.maximum(base, tl.load(x_base + (oh + kh) * W + (ow + kw)))

    lrelu = tl.where(base > 0.0, base, base * LRELU_SLOPE)
    elu = tl.where(lrelu > 0.0, lrelu, tl.exp(lrelu) - 1.0)

    o = out_ptr + (b * C + c) * Hout * Wout + oh * Wout + ow
    tl.store(o, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = kernel_size[0]
        self.kw = kernel_size[1]
        self.lrelu_slope = 0.01  # nn.LeakyReLU default negative_slope

    def forward(self, x):
        B, C, H, W = x.shape
        Hout = H - self.kh + 1
        Wout = W - self.kw + 1
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        _maxpool_leakyrelu_elu_kernel[(B * C * Hout * Wout,)](
            x, out, C, H, W, self.kh, self.kw, Hout, Wout, self.lrelu_slope)
        # The kernel stores results into `out`; return that tensor (same shape
        # as the reference output) rather than the launcher's CompiledKernel.
        return out

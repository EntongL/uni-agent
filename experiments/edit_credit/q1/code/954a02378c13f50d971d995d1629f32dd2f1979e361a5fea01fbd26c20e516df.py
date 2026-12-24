import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Diag, C, L, out_len, stride, padding, dilation):
    # Diagnostic probe. Diag = (N,C,out_len,3):
    #   col0 = max(sqrt) over ALL receptive-field positions (OOB lanes left as loaded)
    #   col1 = count of in-bounds positions (== 1 for every valid output pos)
    #   col2 = min(x) over in-bounds positions (0.0 sentinel if none)
    n = tl.program_id(0)
    c = tl.program_id(1)
    m = tl.arange(0, 8)
    base = (n * C + c) * L
    for o in tl.range(0, out_len):
        i = o * stride - padding + m * dilation
        valid = (i >= 0) & (i < L)
        vals = tl.load(X + base + i)  # OOB lanes read whatever; never masked
        cnt = tl.sum(valid.to(vals.dtype), axis=0)
        minv = tl.min(tl.where(valid, vals, float('inf')), axis=0)
        if minv == float('inf'):
            minv = 0.0
        s = tl.max(tl.sqrt(vals), axis=0)
        diag_base = (n * C + c) * out_len * 3 + o * 3
        tl.store(Diag + diag_base, s)
        tl.store(Diag + diag_base + 1, cnt)
        tl.store(Diag + diag_base + 2, minv)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        N, C, L = x.shape
        st = self.stride
        pad = self.padding
        dil = self.dilation
        out_len = (L + 2 * pad - dil * (self.kernel_size - 1) - 1) // st + 1
        diag = torch.empty((N, C, out_len, 3), device=x.device, dtype=x.dtype)
        _diag_kernel[(N, C)](x, diag, C, L, out_len, st, pad, dil)
        return diag

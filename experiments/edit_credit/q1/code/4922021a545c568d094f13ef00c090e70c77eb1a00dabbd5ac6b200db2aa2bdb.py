import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_hardshrink_kernel(
    y_ptr,
    out_ptr,
    out_features,
    diag_len,
    BLOCK: tl.constexpr,
):
    # y is (batch, out_features) row-major.  Return hardshrink(diag(y)).
    # diag element i is y[i, i] = y[i * out_features + i].
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < diag_len
    v = tl.load(y_ptr + offs * out_features + offs, mask=mask, other=0.0)
    v = v.to(tl.float32)
    result = tl.where((v > 1.0) | (v < -1.0), v, 0.0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        y = self.linear(x)
        batch = x.shape[0]
        diag_len = min(batch, self.out_features)
        out = torch.empty((diag_len,), dtype=x.dtype, device=x.device)
        BLOCK = 32
        grid = ((diag_len + BLOCK - 1) // BLOCK,)
        _diag_hardshrink_kernel[grid](
            y,
            out,
            self.out_features,
            diag_len,
            BLOCK=BLOCK,
        )
        return out

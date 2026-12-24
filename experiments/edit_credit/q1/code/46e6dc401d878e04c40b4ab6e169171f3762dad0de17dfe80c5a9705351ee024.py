import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_diag_hardshrink_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    batch,
    in_features,
    out_features,
    diag_len,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid
    if n >= diag_len:
        return
    offs_k = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, in_features, BLOCK_N):
        k = start + offs_k
        mask_k = k < in_features
        xv = tl.load(x_ptr + n * in_features + k, mask=mask_k, other=0.0)
        wv = tl.load(w_ptr + n * in_features + k, mask=mask_k, other=0.0)
        acc += xv * wv
    val = tl.sum(acc)
    result = tl.where((val > 1.0) | (val < -1.0), val, 0.0)
    tl.store(out_ptr + n, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        w = self.linear.weight
        batch = x.shape[0]
        in_features = self.in_features
        out_features = self.out_features
        diag_len = min(batch, out_features)
        out = torch.empty((diag_len,), dtype=x.dtype, device=x.device)
        BLOCK_N = 64
        grid = (diag_len,)
        _linear_diag_hardshrink_kernel[grid](
            x,
            w,
            out,
            batch,
            in_features,
            out_features,
            diag_len,
            BLOCK_N=BLOCK_N,
        )
        return out

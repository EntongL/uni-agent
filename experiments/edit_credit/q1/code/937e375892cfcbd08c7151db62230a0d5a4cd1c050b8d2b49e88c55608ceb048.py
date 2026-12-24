import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_sum_kernel(X_ptr, OUT_ptr,
                    n_rows, feat_per_row,
                    BLOCK_FEAT: tl.constexpr):
    row = tl.program_id(0)
    base = X_ptr + row * feat_per_row
    acc = tl.zeros((BLOCK_FEAT,), dtype=X_ptr.dtype.element_ty)
    # loop over feature tiles
    for start in tl.range(0, feat_per_row, BLOCK_FEAT):
        offs = start + tl.arange(0, BLOCK_FEAT)
        mask = offs < feat_per_row
        vals = tl.load(base + offs, mask=mask)
        acc += vals
    total = tl.sum(acc, axis=0)
    tl.store(OUT_ptr + row, total)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.view(x.size(0), -1)
        n_rows = x2.size(0)
        feat_per_row = x2.size(1)
        out = torch.empty((n_rows,), device=x.device, dtype=x.dtype)
        # choose block size
        BLOCK_FEAT = triton.next_power_of_2(feat_per_row)
        if BLOCK_FEAT > 65536:
            BLOCK_FEAT = 65536
        grid = (n_rows,)
        _row_sum_kernel[grid](x2, out, n_rows, feat_per_row, BLOCK_FEAT=BLOCK_FEAT)
        return out

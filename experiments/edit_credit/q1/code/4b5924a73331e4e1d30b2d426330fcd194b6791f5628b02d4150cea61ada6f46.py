import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_log_softmax_kernel(X_ptr, Y_ptr,
                             NF,  # num_features (dim size)
                             INV_LN2,  # 1/ln(2)
                             BLOCK_NF: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_NF)
    mask = cols < NF

    x_ptr = X_ptr + row * NF + cols
    x = tl.load(x_ptr, mask=mask, other=1.0)

    # log2(x) = ln(x) / ln(2) = ln(x) * INV_LN2
    lx = tl.log(x) * INV_LN2

    # For masked-out lanes, set lx to -inf so they don't affect max/sum
    lx = tl.where(mask, lx, float('-inf'))

    # log_softmax: y_j = lx_j - max - log(sum_k exp(lx_k - max))
    m = tl.max(lx, axis=0)
    e = tl.exp(lx - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    log_s = tl.log(s)

    result = lx - m - log_s
    result = tl.where(mask, result, 0.0)

    y_ptr = Y_ptr + row * NF + cols
    tl.store(y_ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, dim):
        super().__init__()
        self.num_features = num_features
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        BN, NF = x.shape[0], x.shape[1]
        y = torch.empty_like(x)
        INV_LN2 = 1.4426950408889634  # 1/ln(2)
        BLOCK_NF = triton.next_power_of_2(NF)
        _log2_log_softmax_kernel[(BN,)](x, y, NF, INV_LN2, BLOCK_NF=BLOCK_NF)
        return y

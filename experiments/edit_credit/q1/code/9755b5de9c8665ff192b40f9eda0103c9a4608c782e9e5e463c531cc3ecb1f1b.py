import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log2_log_softmax_kernel(X_ptr, Y_ptr,
                             BN,  # number of rows (batch)
                             NF,  # num_features (dim size)
                             LOG2E: tl.constexpr,
                             BLOCK_NF: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_NF)
    mask = cols < NF

    x_ptr = X_ptr + row * NF + cols
    x = tl.load(x_ptr, mask=mask)

    # log2(x) = log(x) / log(2) = log(x) * LOG2E
    # In Triton, tl.log is natural log
    lx = tl.log(x, mask=mask) * LOG2E

    # log_softmax: y_j = lx_j - log(sum_k exp(lx_k))
    # For numerical stability: y_j = lx_j - max_lx - log(sum_k exp(lx_k - max_lx))
    lx_safe = tl.where(mask, lx, float('-inf'))
    m = tl.max(lx_safe, axis=0)
    # exp(lx - m)
    e = tl.exp(lx_safe - m)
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
        LOG2E = 1.0 / 0.69314718055994530942  # 1/ln(2) = log2(e)
        # BLOCK_NF must be power of 2 >= NF
        BLOCK_NF = triton.next_power_of_2(NF)
        _log2_log_softmax_kernel[(BN,)](x, y, BN, NF, LOG2E, BLOCK_NF=BLOCK_NF)
        return y

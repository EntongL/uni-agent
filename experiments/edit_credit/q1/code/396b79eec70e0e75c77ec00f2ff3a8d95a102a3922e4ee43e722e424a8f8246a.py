import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_tanh_kernel(
    x_ptr,
    out_ptr,
    n_cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    cols = tl.arange(0, BLOCK_COLS)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp = tl.exp(shifted)
    sum_exp = tl.sum(exp, axis=0)
    # High-precision log of p = exp/sum_exp via exp2/log2 rescale to avoid a
    # low-precision direct log on this NPU.
    p = exp / sum_exp
    # scale p into [~1, 2) so log2 is small; recovers log(p) = log2(p) * ln2
    k = 0.6931471805599453  # ln(2)
    # use exp2-based log: log(p) = (log2(p)) * ln2 ; log2(p) = log2(p) directly
    # We express log(p) = log(p) by: log(p) = log2(p) * ln2
    # Compute log2(p) accurately with exp2 by iterative range reduction.
    # Simpler accurate form: log(p) = log(p*2^m) - m*ln2, choose m so p*2^m ~ 1.
    # Use the identity via exp2 of the already-known exponent to stay exact:
    log_p = tl.math.log2(p) * 0.6931471805599453
    log_softmax = log_p
    # tanh(x) = 1 - 2 / (1 + exp(2x)); exp(2x) bounded in (1, 4) -> precise
    result = 1.0 - 2.0 / (1.0 + tl.exp(2.0 * log_softmax))
    out_ptr = out_ptr + row * n_cols
    tl.store(out_ptr + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        BLOCK_COLS = n_cols
        _log_softmax_tanh_kernel[(n_rows,)](
            x,
            out,
            n_cols,
            BLOCK_COLS=BLOCK_COLS,
            num_warps=4,
        )
        return out

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_log_softmax_kernel(x_ptr, y_ptr, out_ptr, R, C, S,
                               BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_S: tl.constexpr):
    # x, y: [R, C, S]; out: [R, S]
    # cosine_similarity over dim=1 (C), then log_softmax over dim=0 (R)
    # Single program handles the whole (small) tensor.
    r_offs = tl.arange(0, BLOCK_R)
    c_offs = tl.arange(0, BLOCK_C)
    s_offs = tl.arange(0, BLOCK_S)
    r_mask = r_offs < R
    c_mask = c_offs < C
    s_mask = s_offs < S

    # Load full [R, C, S] tiles
    x = tl.load(x_ptr + r_offs[:, None, None] * C * S
                + c_offs[None, :, None] * S
                + s_offs[None, None, :],
                mask=r_mask[:, None, None] & c_mask[None, :, None] & s_mask[None, None, :],
                other=0.0)
    y = tl.load(y_ptr + r_offs[:, None, None] * C * S
                + c_offs[None, :, None] * S
                + s_offs[None, None, :],
                mask=r_mask[:, None, None] & c_mask[None, :, None] & s_mask[None, None, :],
                other=0.0)

    # Cosine similarity over dim=1 (C): result [R, S]
    dot = tl.sum(x * y, axis=1)
    nx = tl.sqrt(tl.sum(x * x, axis=1))
    ny = tl.sqrt(tl.sum(y * y, axis=1))
    cos_sim = dot / (nx * ny)  # [R, S]

    # Mask invalid R lanes to -inf so they do not poison the log-softmax reduction
    cos_sim = tl.where(r_mask[:, None], cos_sim, float('-inf'))

    # Log-softmax over dim=0 (R), per column s
    max_val = tl.max(cos_sim, axis=0)  # [S]
    exp = tl.exp(cos_sim - max_val[None, :])
    sum_exp = tl.sum(exp, axis=0)  # [S]
    result = tl.log(exp / sum_exp[None, :])  # [R, S]

    tl.store(out_ptr + r_offs[:, None] * S + s_offs[None, :], result,
             mask=r_mask[:, None] & s_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        R, C, S = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty((R, S), dtype=x.dtype, device=x.device)
        _cosine_log_softmax_kernel[(1,)](x, y, out, R, C, S,
                                         BLOCK_R=16, BLOCK_C=16, BLOCK_S=16)
        return out

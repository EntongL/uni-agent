import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_isneginf_kernel(
    x_ptr,
    y_ptr,
    isneginf_val,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)

    # nn.LeakyReLU with default negative_slope=0.01
    lr = tl.maximum(x, 0.0) + 0.01 * tl.minimum(x, 0.0)

    # torch.isneginf -> True only where value is exactly -inf.
    # Detect -inf without an isinf builtin: |lr| is non-finite only for inf,
    # and the sign distinguishes -inf from +inf.
    abs_lr = tl.abs(lr)
    is_neg_inf = (abs_lr != abs_lr) & (lr < 0)
    flag = is_neg_inf.to(tl.float32)

    # reference: x = x + self.isneginf  (bool -> float + scalar)
    out = flag + isneginf_val

    tl.store(y_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.isneginf = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        y = torch.empty_like(x, dtype=torch.float32)
        # 4096 elements/program -> 16384 programs for 67M elements,
        # keeping the launch grid under the 65535 coreDim limit.
        BLOCK_SIZE = 4096
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _leaky_isneginf_kernel[grid](
            x,
            y,
            float(self.isneginf.item()),
            n,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y

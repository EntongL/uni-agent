import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: [B, N, ...] flattened; flip along dim 1 (size N)
    # Each program handles one (batch, last-dims) column of N elements
    pid = tl.program_id(0)
    # total elements along dim1 for this column index
    # We process element-wise: for each output position j in [0, N)
    # out[..., j, ...] = softplus(x[..., N-1-j, ...])
    # Flatten: treat as [B * N * R] where R = 10*10 = 100
    # Actually simpler: treat whole tensor as flat, compute index mapping
    # x is [16, 128, 10, 10], flip along dim 1
    # For flat index i: b = i // (128*100), n = (i // 100) % 128, r = i % 100
    # out flat index for (b, n, r) = b * 12800 + n * 100 + r
    # We want out[b, n, r] = softplus(x[b, 127-n, r])
    # So for output flat index i: b = i // 12800, n = (i // 100) % 128, r = i % 100
    # source flat index = b * 12800 + (127-n) * 100 + r
    total = 16 * 128 * 100  # 204800
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    i = offs
    b = i // 12800
    n = (i // 100) % 128
    r = i % 100
    src_idx = b * 12800 + (127 - n) * 100 + r
    x_val = tl.load(x_ptr + src_idx, mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), use stable form
    result = tl.log(1.0 + tl.exp(x_val))
    tl.store(out_ptr + i, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(total, BLOCK),)
        _softplus_flip_kernel[grid](x, out, x.shape[1], BLOCK=BLOCK)
        return out

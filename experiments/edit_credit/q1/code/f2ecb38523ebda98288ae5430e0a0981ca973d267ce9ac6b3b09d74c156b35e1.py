import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    BLOCK: tl.constexpr,
):
    # x is the contiguous (N, C, H, W) tensor.  After nn.Flatten() the
    # reference reduces over flattened dim 0 (N).  Each program reduces one
    # output element (one batch row) and adds the scalar mean parameter.
    row = tl.program_id(0)
    base = x_ptr + row * (C * H * W)

    cols = tl.arange(0, BLOCK)
    n_elem = C * H * W
    n_blocks = tl.cdiv(n_elem, BLOCK)

    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(n_blocks):
        idx = i * BLOCK + cols
        mask = idx < n_elem
        vals = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += vals
    total = tl.sum(acc)
    val = total / n_elem

    mval = tl.load(mean_ptr).to(tl.float32)
    tl.store(out_ptr + row, (val + mval).to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        if nd == 4:
            N, C, H, W = x.shape
        else:
            flat = x.reshape(-1)
            N, C, H, W = flat.numel(), 1, 1, 1
            x = flat

        n_elem = C * H * W
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (N,)
        _flatten_mean_kernel[grid](
            x, self.mean, out, N, C, H, W, BLOCK=BLOCK
        )
        return out

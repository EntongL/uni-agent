import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    max_value,
    D: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * D * W
    out_base = out_ptr + row * D * W
    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for start in range(0, D * W, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        m = idx < D * W
        vals = tl.load(base + idx, mask=m, other=float('-inf'))
        acc = tl.maximum(acc, vals)
    thresh = tl.max(acc) * max_value
    for start in range(0, D * W, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        m = idx < D * W
        vals = tl.load(base + idx, mask=m, other=0.0)
        res = tl.where(vals > thresh, mask_value, vals)
        tl.store(out_base + idx, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B, D, H, W = x.shape
        N = D * H * W
        BLOCK = 1
        while BLOCK < N:
            BLOCK *= 2
        _amax_masked_fill_kernel[(B,)](
            x, out, self.mask_value, self.max_value,
            D=D, W=W * H, BLOCK=BLOCK,
        )
        return out

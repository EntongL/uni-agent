import torch
import triton
import triton.language as tl


@triton.jit
def _amax_masked_fill_kernel(
    x_ptr,
    out_ptr,
    N,
    mask_value,
    max_value,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + offs
        m = idx < N
        vals = tl.load(x_ptr + row * N + idx, mask=m, other=float('-inf'))
        acc = tl.maximum(acc, vals)
    row_max = tl.max(acc)
    thresh = row_max * max_value
    for start in range(0, N, BLOCK):
        idx = start + offs
        m = idx < N
        vals = tl.load(x_ptr + row * N + idx, mask=m, other=0.0)
        res = tl.where(vals > thresh, mask_value, vals)
        tl.store(out_ptr + row * N + idx, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        B = x.shape[0]
        N = x[0].numel()
        BLOCK = max(1, triton.next_power_of_2(N))
        _amax_masked_fill_kernel[(B,)](
            x, out, N, self.mask_value, self.max_value, BLOCK=BLOCK,
        )
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_rd0(
    x_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr,
    n: tl.constexpr, BLOCK: tl.constexpr,
):
    # out[c] = all_r all_k (x[r, c + k * n] != 0); out length C
    pid = tl.program_id(0)
    c_off = pid * BLOCK + tl.arange(0, BLOCK)
    c_mask = c_off < C
    acc = tl.full([BLOCK], 1, tl.int32)
    for r in range(R):
        for k in range(n):
            col = c_off + k * n
            val = tl.load(x_ptr + r * C + col, mask=c_mask, other=0)
            acc = acc & (val != 0).to(tl.int32)
    tl.store(out_ptr + c_off, acc.to(tl.int8), mask=c_mask)


@triton.jit
def _repeat_all_rd1(
    x_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr,
    n: tl.constexpr, BLOCK: tl.constexpr,
):
    # out[r] = all_c all_k (x[r + k * n, c] != 0); out length R
    pid = tl.program_id(0)
    r_off = pid * BLOCK + tl.arange(0, BLOCK)
    r_mask = r_off < R
    acc = tl.full([BLOCK], 1, tl.int32)
    for c in range(C):
        for k in range(n):
            row = r_off + k * n
            val = tl.load(x_ptr + row * C + c, mask=r_mask, other=0)
            acc = acc & (val != 0).to(tl.int32)
    tl.store(out_ptr + r_off, acc.to(tl.int8), mask=r_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        rd = self.reduction_dim
        n = self.repeat_interleave_amount
        out_len = C if rd == 0 else R
        out = torch.empty(out_len, dtype=torch.bool, device=x.device)

        BLOCK = 32
        grid = (triton.cdiv(out_len, BLOCK),)
        if rd == 0:
            _repeat_all_rd0[grid](x, out, R, C, n, BLOCK=BLOCK)
        else:
            _repeat_all_rd1[grid](x, out, R, C, n, BLOCK=BLOCK)
        return out

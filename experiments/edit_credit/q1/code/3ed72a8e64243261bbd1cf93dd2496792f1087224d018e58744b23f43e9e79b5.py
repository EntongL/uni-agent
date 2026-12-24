import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_kernel(
    x_ptr, out_ptr,
    R: tl.constexpr, C: tl.constexpr,
    reduction_dim: tl.constexpr, repeat_amount: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # torch.all(torch.repeat_interleave(x, n, dim=rd), dim=rd)
    # Output dtype is bool; true iff no reduced element is exactly zero.
    pid = tl.program_id(0)

    if reduction_dim == 0:
        # out[c] = all_r all_k (x[r, c + k * n] != 0); out length C
        c_off = pid * BLOCK + tl.arange(0, BLOCK)
        r_off = tl.arange(0, R)
        c_mask = c_off < C
        acc = tl.full([BLOCK], 1, tl.int32)
        for k in range(repeat_amount):
            col = c_off + k * repeat_amount
            val = tl.load(x_ptr + r_off[:, None] * C + col[None, :],
                          mask=(r_off < R)[:, None] & (col < C)[None, :], other=0)
            acc = acc & tl.min((val != 0).to(tl.int32), axis=0)
        tl.store(out_ptr + c_off, acc.to(tl.int8), mask=c_mask)
    else:
        # out[r] = all_c all_k (x[r + k * n, c] != 0); out length R
        r_off = pid * BLOCK + tl.arange(0, BLOCK)
        c_off = tl.arange(0, C)
        r_mask = r_off < R
        acc = tl.full([BLOCK], 1, tl.int32)
        for k in range(repeat_amount):
            row = r_off + k * repeat_amount
            val = tl.load(x_ptr + row[:, None] * C + c_off[None, :],
                          mask=(row < R)[:, None] & (c_off < C)[None, :], other=0)
            acc = acc & tl.min((val != 0).to(tl.int32), axis=1)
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
        out_len = C if rd == 0 else R
        out = torch.empty(out_len, dtype=torch.bool, device=x.device)

        BLOCK = 32
        grid = (triton.cdiv(out_len, BLOCK),)
        _repeat_all_kernel[grid](
            x, out, R, C, rd, self.repeat_interleave_amount,
            BLOCK=BLOCK,
        )
        return out

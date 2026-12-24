import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_all_kernel(
    x_ptr, out_ptr,
    R, C,
    reduction_dim, repeat_amount,
    BLOCK: tl.constexpr,
):
    # torch.all(torch.repeat_interleave(x, n, dim=rd), dim=rd)
    # reduction_dim == 0: output is 1-D of length C
    # reduction_dim == 1: output is 1-D of length R
    pid = tl.program_id(0)

    if reduction_dim == 0:
        # out[c] = all_r all_k (x[r, c + k * n] != 0)
        c_off = pid * BLOCK + tl.arange(0, BLOCK)
        c_mask = c_off < C
        r_off = tl.arange(0, R)
        acc = tl.full([BLOCK], 1, tl.int32)
        for r in range(R):
            for k in range(repeat_amount):
                col = c_off + k * repeat_amount
                val = tl.load(x_ptr + r * C + col, mask=c_mask, other=0)
                acc = acc & (val != 0).to(tl.int32)
        tl.store(out_ptr + c_off, acc, mask=c_mask)
    else:
        # out[r] = all_c all_k (x[r + k * n, c] != 0)
        r_off = pid * BLOCK + tl.arange(0, BLOCK)
        r_mask = r_off < R
        c_off = tl.arange(0, C)
        acc = tl.full([BLOCK], 1, tl.int32)
        for c in range(C):
            for k in range(repeat_amount):
                row = r_off + k * repeat_amount
                val = tl.load(x_ptr + row * C + c, mask=r_mask, other=0)
                acc = acc & (val != 0).to(tl.int32)
        tl.store(out_ptr + r_off, acc, mask=r_mask)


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
        out = torch.empty(out_len, dtype=x.dtype, device=x.device)

        BLOCK = 32
        grid = (triton.cdiv(out_len, BLOCK),)
        _repeat_all_kernel[grid](
            x, out, R, C, rd, self.repeat_interleave_amount,
            BLOCK=BLOCK,
        )
        return out

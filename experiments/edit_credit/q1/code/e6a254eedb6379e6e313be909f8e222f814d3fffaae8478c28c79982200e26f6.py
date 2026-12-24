import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_all_kernel(
    X, Out,
    M, N,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x: (M, N). reduction dim R in {0,1}.
    # out = all-reduction of repeat_interleave(x, R, dim=R) along dim R.
    # Repeating along the reduced dim only duplicates elements, so the
    # all-reduction equals reducing x directly along dim R.
    # torch.all semantics here == "all elements nonzero".
    # Single dispatch; the reduced/outer axis is selected by the R constexpr.
    if R == 0:
        OUT_LEN = N
        RED_LEN = M
    else:
        OUT_LEN = M
        RED_LEN = N

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < OUT_LEN

    acc = tl.full([BLOCK], 1, dtype=tl.int32)
    for r0 in range(0, RED_LEN, BLOCK):
        r_offs = r0 + tl.arange(0, BLOCK)
        r_mask = r_offs < RED_LEN
        if R == 0:
            ptr = X + r_offs[:, None] * N + offs[None, :]
            m = r_mask[:, None] & mask[None, :]
            x = tl.load(ptr, mask=m, other=1.0)
            nz = (x != 0).to(tl.int32)
            acc = acc * tl.min(nz, 0)
        else:
            ptr = X + offs[:, None] * N + r_offs[None, :]
            m = mask[:, None] & r_mask[None, :]
            x = tl.load(ptr, mask=m, other=1.0)
            nz = (x != 0).to(tl.int32)
            acc = acc * tl.min(nz, 1)
    tl.store(Out + offs, acc.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, repeat_interleave_amount, reduction_dim):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.repeat_interleave_amount = repeat_interleave_amount
        self.reduction_dim = reduction_dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        R = self.reduction_dim
        out_len = N if R == 0 else M
        out = torch.empty((out_len,), dtype=torch.bool, device=x.device)
        BLOCK = 32
        grid = (triton.cdiv(out_len, BLOCK),)
        _repeat_interleave_all_kernel[grid](
            x, out, M, N, R,
            BLOCK=BLOCK,
        )
        return out

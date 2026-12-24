import torch
import triton
import triton.language as tl


@triton.jit
def _any_cos_kernel(X, Out, M, R,
                    BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr):
    # Reduce `any` (nonzero) over the last contiguous axis R of a [M, R] tile,
    # then apply cos.  The whole row is covered by one BLOCK_R tile (R is
    # rounded up to a power of two), so a single in-tile reduction suffices.
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = tl.arange(0, BLOCK_R)
    m_mask = offs_m < M
    r_mask = offs_r < R
    mask = m_mask[:, None] & r_mask[None, :]
    x = tl.load(X + offs_m[:, None] * R + offs_r[None, :], mask=mask, other=0.0)
    nz = x != 0
    any_ = tl.max(tl.where(nz, 1, 0), axis=1)
    y = tl.cos(any_.to(tl.float32))
    tl.store(Out + offs_m, y, mask=m_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.input_size]
        flat = x.view(-1, R)
        M = flat.shape[0]
        out = torch.empty((M,), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        BLOCK_R = triton.next_power_of_2(R)
        grid = (triton.cdiv(M, BLOCK_M),)
        _any_cos_kernel[grid](flat, out, M, R, BLOCK_M=BLOCK_M, BLOCK_R=BLOCK_R)
        return out.view(flat.shape[:-1])

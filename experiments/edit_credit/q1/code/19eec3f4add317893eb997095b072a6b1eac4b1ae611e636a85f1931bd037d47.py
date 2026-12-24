import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lppool1d_kernel(
    x_ptr,
    out_ptr,
    B, C, L,
    p,
    K,
    S,
    J,
    BLOCK_C: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    j = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    i_off = tl.arange(0, BLOCK_I)

    c_mask = c_off < C
    i_mask = i_off < K

    # window start index in L for this output position j
    base = j * S
    # gather x[b, c, base + i]  -> shape [BLOCK_C, BLOCK_I], contiguous in L
    idx = base + i_off
    x_ptrs = x_ptr + pid_b * C * L + c_off[:, None] * L + idx[None, :]
    load_mask = c_mask[:, None] & i_mask[None, :]
    x = tl.load(x_ptrs, mask=load_mask, other=0.0)

    # Lp norm: (sum |x|^p)^(1/p)
    # For p == 2 use sqrt of sum of squares (no exp/log power path).
    if p == 2.0:
        acc = tl.sum(x * x, axis=1)
        res = tl.sqrt(acc)
    else:
        absx = tl.abs(x)
        absx = tl.where(absx > 0.0, absx, 1.0)
        term = tl.exp(p * tl.log(absx))
        acc = tl.sum(term, axis=1)
        inv_p = 1.0 / p
        res = tl.exp(inv_p * tl.log(acc))

    out_ptrs = out_ptr + pid_b * C * J + c_off * J + j
    tl.store(out_ptrs, res, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, norm_type, kernel_size, stride):
        super().__init__()
        self.p = float(norm_type)
        self.K = int(kernel_size)
        self.S = int(stride)

    def forward(self, x):
        B, C, L = x.shape
        p = self.p
        K = self.K
        S = self.S
        J = (L - K) // S + 1

        out = torch.empty((B, C, J), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_I = 32

        grid = (B, triton.cdiv(C, BLOCK_C), J)
        _lppool1d_kernel[grid](
            x, out,
            B, C, L,
            p, K, S, J,
            BLOCK_C=BLOCK_C,
            BLOCK_I=BLOCK_I,
        )
        return out

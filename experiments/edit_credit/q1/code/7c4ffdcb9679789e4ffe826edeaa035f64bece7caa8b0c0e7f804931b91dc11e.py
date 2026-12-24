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
    BLOCK_J: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_j = tl.program_id(2)

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    j_off = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    i_off = tl.arange(0, BLOCK_I)

    c_mask = c_off < C
    j_mask = j_off < J
    i_mask = i_off < K

    # window start index in L for each (c, j)
    base = j_off * S
    # gather x[b, c, base + i]
    # shape: [BLOCK_C, BLOCK_J, BLOCK_I]
    idx = base[None, :, None] + i_off[None, None, :]
    x_ptrs = x_ptr + pid_b * C * L + c_off[:, None, None] * L + idx
    load_mask = c_mask[:, None, None] & j_mask[None, :, None] & i_mask[None, None, :]
    x = tl.load(x_ptrs, mask=load_mask, other=0.0)

    # Lp norm: (sum |x|^p)^(1/p)
    # |x|^p computed as exp(p * log(|x|)) to avoid runtime-float pow
    absx = tl.abs(x)
    absx = tl.where(absx > 0.0, absx, 1.0)
    term = tl.exp(p * tl.log(absx))
    acc = tl.sum(term, axis=2)
    inv_p = 1.0 / p
    res = tl.exp(inv_p * tl.log(acc))

    out_ptrs = out_ptr + pid_b * C * J + c_off[:, None] * J + j_off[None, :]
    tl.store(out_ptrs, res, mask=(c_mask[:, None] & j_mask[None, :]))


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
        BLOCK_J = 32
        BLOCK_I = 32

        grid = (B, triton.cdiv(C, BLOCK_C), triton.cdiv(J, BLOCK_J))
        _lppool1d_kernel[grid](
            x, out,
            B, C, L,
            p, K, S, J,
            BLOCK_C=BLOCK_C,
            BLOCK_J=BLOCK_J,
            BLOCK_I=BLOCK_I,
        )
        return out

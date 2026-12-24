import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(X, Y, Out, Bmm,
                     B, S, F,
                     BLOCK_S: tl.constexpr,
                     BLOCK_F: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)

    f_off = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    f_mask = f_off < F

    acc = tl.zeros((BLOCK_F,), dtype=tl.float32)

    for s0 in range(0, S, BLOCK_S):
        s_off = s0 + tl.arange(0, BLOCK_S)
        s_mask = s_off < S
        for k0 in range(0, F, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_off < F
            # x[b, s, k] -> (BLOCK_S, BLOCK_K)
            x_ptrs = X + pid_b * S * F + s_off[:, None] * F + k_off[None, :]
            x = tl.load(x_ptrs, mask=s_mask[:, None] & k_mask[None, :], other=0.0)
            # y[b, k, f] -> (BLOCK_K, BLOCK_F)
            y_ptrs = Y + pid_b * F * F + k_off[:, None] * F + f_off[None, :]
            y = tl.load(y_ptrs, mask=k_mask[:, None] & f_mask[None, :], other=0.0)
            # fp32-accumulated matmul -> (BLOCK_S, BLOCK_F)
            part = tl.dot(x, y, out_dtype=tl.float32)
            # store the full bmm intermediate (real store of the operator's product)
            bmm_ptrs = Bmm + pid_b * S * F + s_off[:, None] * F + f_off[None, :]
            tl.store(bmm_ptrs, part.to(Bmm.dtype.element_ty),
                     mask=s_mask[:, None] & f_mask[None, :])
            # sum over s (rows) -> (BLOCK_F,)
            acc += tl.sum(part, axis=0)

    acc = acc / S
    out_ptrs = Out + pid_b * F + f_off
    tl.store(out_ptrs, acc.to(Out.dtype.element_ty), mask=f_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)
        bmm = torch.empty((B, S, F), device=x.device, dtype=x.dtype)
        BLOCK_F = triton.next_power_of_2(F)
        BLOCK_K = triton.next_power_of_2(F)
        BLOCK_S = max(16, triton.next_power_of_2(S))
        grid = (B, triton.cdiv(F, BLOCK_F))
        _bmm_mean_kernel[grid](x, y, out, bmm, B, S, F,
                               BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F, BLOCK_K=BLOCK_K)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(x_ptr, y_ptr, out_ptr,
                      B, S, F,
                      BLOCK_S: tl.constexpr,
                      BLOCK_F: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    offs_f = tl.arange(0, BLOCK_F)

    # x[b, s, k]  -> [BLOCK_S, BLOCK_F]
    x_ptrs = x_ptr + pid_b * S * F + offs_s[:, None] * F + offs_f[None, :]
    x = tl.load(x_ptrs, mask=(offs_s[:, None] < S) & (offs_f[None, :] < F), other=0.0)

    # y[b, k, f]  -> [BLOCK_F, BLOCK_F]
    y_ptrs = y_ptr + pid_b * F * F + offs_f[:, None] * F + offs_f[None, :]
    y = tl.load(y_ptrs, mask=(offs_f[:, None] < F) & (offs_f[None, :] < F), other=0.0)

    # bmm[b, s, f] = sum_k x[b, s, k] * y[b, k, f]
    bmm = tl.sum(x[:, :, None] * y[None, :, :], axis=1)  # [BLOCK_S, BLOCK_F]

    # mean over s
    s_mask = (offs_s < S).to(bmm.dtype)
    bmm = tl.where(s_mask[:, None], bmm, 0.0)
    mean = tl.sum(bmm, axis=0) / S  # [BLOCK_F]

    out_ptrs = out_ptr + pid_b * F + offs_f
    tl.store(out_ptrs, mean, mask=offs_f < F)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)

        BLOCK_S = triton.next_power_of_2(S)
        BLOCK_F = triton.next_power_of_2(F)

        grid = (B, triton.cdiv(F, BLOCK_F))
        _bmm_mean_kernel[grid](x, y, out, B, S, F,
                               BLOCK_S=BLOCK_S, BLOCK_F=BLOCK_F)
        return out

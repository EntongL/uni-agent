import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_mean_kernel(X, Y, Out,
                     B, S, F,
                     BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_f = tl.program_id(1)

    k_off = tl.arange(0, BLOCK_K)
    k_mask = k_off < F

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

    for s in range(0, S):
        # x[b, s, k] row -> (BLOCK_K,)
        x_ptrs = X + pid_b * S * F + s * F + k_off
        x = tl.load(x_ptrs, mask=k_mask, other=0.0)
        # y[b, k, f] column -> (BLOCK_K,)
        y_ptrs = Y + pid_b * F * F + k_off * F + pid_f
        y = tl.load(y_ptrs, mask=k_mask, other=0.0)
        # elementwise product in fp32, then sum over k
        prod = x.to(tl.float32) * y.to(tl.float32)
        acc += prod

    val = tl.sum(acc) / S
    out_ptrs = Out + pid_b * F + pid_f
    tl.store(out_ptrs, val.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, S, F = x.shape
        out = torch.empty((B, F), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(F)
        grid = (B, F)
        _bmm_mean_kernel[grid](x, y, out, B, S, F, BLOCK_K=BLOCK_K)
        return out

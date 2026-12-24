import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(
    X_ptr, SET_ptr, OUT_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    row_base = X_ptr + pid_m * N
    out_base = OUT_ptr + pid_m * N

    for n0 in range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        n_mask = n_off < N
        x = tl.load(row_base + n_off, mask=n_mask, other=0.0)
        x = tl.abs(x)
        x = x.to(tl.float64)
        xb = tl.broadcast_to(x[:, None], (BLOCK_N, BLOCK_K))
        x_ok = tl.broadcast_to(n_mask[:, None], (BLOCK_N, BLOCK_K))

        hit = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.int1)
        for k0 in range(0, K, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            k_mask = k_off < K
            s = tl.load(SET_ptr + k_off, mask=k_mask, other=0.0)
            s = s.to(tl.float64)
            s_ok = k_mask
            eq = (xb == s[None, :]) & (x_ok & s_ok[None, :])
            hit = hit | eq
        anyhit = tl.max(tl.where(hit, 1, 0), axis=1)
        tl.store(out_base + n_off, anyhit > 0, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        K = self.isin_input.numel()
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        BLOCK_N = min(triton.next_power_of_2(N), 256)
        BLOCK_K = min(triton.next_power_of_2(K), 64)
        grid = (M,)
        _abs_isin_kernel[grid](
            x, self.isin_input, out, M, N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out

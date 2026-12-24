import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_kernel(x_ptr, set_ptr, out_ptr,
                      N, K,
                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    n_mask = offs_n < N
    k_mask = offs_k < K

    # load x tile (BLOCK_N, BLOCK_K), apply abs
    x = tl.load(x_ptr + offs_n[:, None] * K + offs_k[None, :],
                mask=n_mask[:, None] & k_mask[None, :], other=0.0)
    x = tl.abs(x)

    # load set tile (BLOCK_K, BLOCK_K)
    setv = tl.load(set_ptr + offs_k[:, None] * K + offs_k[None, :],
                   mask=k_mask[:, None] & k_mask[None, :], other=0.0)

    # broadcast-compare: (BLOCK_N, 1) vs (1, BLOCK_K) -> (BLOCK_N, BLOCK_K)
    hit = (x[:, None] == setv[None, :])
    # reduce over set axis (axis=1)
    res = tl.max(hit.to(tl.int32), axis=1)

    tl.store(out_ptr + offs_n, res.to(tl.int1), mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        N = x2.numel()
        K = self.isin_input.numel()

        out = torch.empty(N, dtype=torch.bool, device=x.device)

        BLOCK_N = 64
        BLOCK_K = max(64, triton.next_power_of_2(K))

        grid = (triton.cdiv(N, BLOCK_N),)
        _abs_isin_kernel[grid](x2, self.isin_input, out, N, K,
                               BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)

        return out.reshape(orig_shape)

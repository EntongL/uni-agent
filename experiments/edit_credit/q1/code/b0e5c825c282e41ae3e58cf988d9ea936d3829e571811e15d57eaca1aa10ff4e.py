import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_argmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    x_row = row * K
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        k_mask = k_off < K
        xk = tl.load(x_ptr + x_row + k_off, mask=k_mask, other=0.0)
        n_off = tl.arange(0, BN)
        n_mask = n_off < N
        w = tl.load(w_ptr + n_off[:, None] * K + k_off[None, :],
                    mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.sum(xk[None, :] * w, axis=1)
    n_off = tl.arange(0, BN)
    n_mask = n_off < N
    bias = tl.load(b_ptr + n_off, mask=n_mask, other=0.0)
    out = acc + bias
    out = tl.where(n_mask, out, float('-inf'))
    best_val = tl.max(out)
    best_idx = tl.argmax(out, axis=0)
    tl.store(out_ptr + row, best_idx)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.bias = torch.nn.Parameter(torch.empty(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        bound = (1.0 / in_features) ** 0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
        M, K = x.shape
        N = self.out_features
        BM = 1
        BN = max(16, triton.next_power_of_2(N))
        BK = min(64, triton.next_power_of_2(K))
        _linear_argmax_kernel[(M,)](
            x, self.weight, self.bias, out,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
            num_warps=4,
        )
        return out

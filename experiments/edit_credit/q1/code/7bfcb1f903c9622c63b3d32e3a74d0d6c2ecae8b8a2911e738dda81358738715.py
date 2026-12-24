import torch
import triton
import triton.language as tl


@triton.jit
def _topk_kernel(X, OUT_V, OUT_I, k, min_val, max_val, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * D

    col_off = tl.arange(0, BLOCK_D)
    col_mask = col_off < D
    x = tl.load(base + col_off, mask=col_mask, other=float('-inf'))

    for kk in range(k):
        m = tl.max(x)
        idx = tl.argmax(x, axis=0)
        v = tl.where(col_off == idx, m, float('-inf'))
        cv = tl.maximum(tl.minimum(v, max_val), min_val)
        tl.store(OUT_V + row * k + kk, cv)
        tl.store(OUT_I + row * k + kk, idx)
        x = tl.where(col_off == idx, float('-inf'), x)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super(ModelNew, self).__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x2 = x.reshape(-1, x.shape[-1])
        N, D = x2.shape
        K = self.k
        top_values = torch.empty((N, K), dtype=x2.dtype, device=x2.device)
        top_indices = torch.empty((N, K), dtype=torch.int64, device=x2.device)

        BLOCK_D = triton.next_power_of_2(max(D, 1))
        _topk_kernel[(N,)](
            x2, top_values, top_indices, K,
            self.min_val, self.max_val, D, BLOCK_D,
        )

        top_values = top_values.reshape(*x.shape[:-1], K)
        top_indices = top_indices.reshape(*x.shape[:-1], K)
        return top_values, top_indices

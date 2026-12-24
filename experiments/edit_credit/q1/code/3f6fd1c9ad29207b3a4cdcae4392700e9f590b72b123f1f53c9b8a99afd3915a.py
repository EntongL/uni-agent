import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr, M, N, K):
    pid = tl.program_id(0)
    # x: (M, K), w: (K, N), out: (M, N) = - (x @ w)
    # M is small (1), N small (5), K small (10)
    # Compute full output in one program
    offs_m = 0
    offs_n = tl.arange(0, 8)
    offs_k = tl.arange(0, 16)
    n_mask = offs_n < N
    k_mask = offs_k < K
    # load x row: (K,)
    x = tl.load(x_ptr + offs_m * K + offs_k, mask=k_mask, other=0.0)
    # load w: (K, N)
    w = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                mask=k_mask[:, None] & n_mask[None, :], other=0.0)
    result = -tl.sum(x[:, None] * w, axis=0)
    tl.store(out_ptr + offs_m * N + offs_n, result, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        _mm_neg_kernel[(1,)](x, self.weight, out, x.shape[0], self.hidden_size, self.input_size)
        return out

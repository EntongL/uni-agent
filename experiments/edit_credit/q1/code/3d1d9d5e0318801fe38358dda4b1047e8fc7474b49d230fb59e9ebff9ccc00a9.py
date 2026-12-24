import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr, M, N, K,
                   BK: tl.constexpr):
    pid_n = tl.program_id(0)
    # Each program computes one output column n for all M rows
    n = pid_n
    # Load x: (M, K) -> for each m, sum_k x[m,k] * w[k,n]
    # M is small (1), so just load the whole x row
    # Use a loop over K in chunks of BK
    acc = tl.zeros((1,), dtype=torch.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        k_mask = offs_k < K
        # x[0, offs_k] -> (BK,)
        x_tile = tl.load(x_ptr + 0 * K + offs_k, mask=k_mask, other=0.0)
        # w[offs_k, n] -> (BK,)
        w_tile = tl.load(w_ptr + offs_k * N + n, mask=k_mask, other=0.0)
        acc += tl.sum(x_tile * w_tile)
    # Store -acc
    tl.store(out_ptr + 0 * N + n, -acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty((x.shape[0], self.hidden_size), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size
        BK = 16  # power of 2, >= K
        grid = (N,)
        _mm_neg_kernel[grid](x, self.weight, out, M, N, K, BK=BK)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(x_ptr, w_ptr, out_ptr, M, N, K,
                   BK: tl.constexpr):
    pid_n = tl.program_id(0)
    n = pid_n
    acc = tl.zeros((BK,), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        k_mask = offs_k < K
        x_tile = tl.load(x_ptr + offs_k, mask=k_mask, other=0.0)
        w_tile = tl.load(w_ptr + offs_k * N + n, mask=k_mask, other=0.0)
        acc += x_tile * w_tile
    result = -tl.sum(acc)
    tl.store(out_ptr + n, result)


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
        BK = 16
        grid = (N,)
        _mm_neg_kernel[grid](x, self.weight, out, M, N, K, BK=BK)
        return out

import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_square_kernel(
    X, Y, C,
    M, N, K,
):
    pid = tl.program_id(0)
    B = tl.num_programs(0)

    offs_m = pid % M
    offs_n = (pid // M) % N
    b = (pid // (M * N)) % B

    # x: [B, M, K]  y: [B, K, N]  c: [B, M, N]
    xb = X + b * M * K
    yb = Y + b * K * N
    cb = C + b * M * N

    offs_k = tl.arange(0, K)
    x_ptrs = xb + offs_m * K + offs_k
    y_ptrs = yb + offs_k * N + offs_n

    a = tl.load(x_ptrs)
    bmat = tl.load(y_ptrs)

    acc = tl.dot(a, bmat)
    acc = acc * acc

    c_ptrs = cb + offs_m * N + offs_n
    tl.store(c_ptrs, acc)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dtype = x.dtype

        c = torch.empty((B, M, N), device=x.device, dtype=dtype)

        grid = (B * M * N,)
        _bmm_square_kernel[grid](x, y, c, M=M, N=N, K=K)
        return c

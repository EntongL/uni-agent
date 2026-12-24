import torch
import triton
import triton.language as tl


@triton.jit
def _mm_neg_kernel(X, W, OUT,
                   M, N, K,
                   BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_k = tl.arange(0, BLOCK_SIZE)

    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_SIZE)):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc += tl.dot(a, b)
        x_ptrs += BLOCK_SIZE
        w_ptrs += BLOCK_SIZE * N

    result = -acc.to(OUT.dtype.element_ty)
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, hidden_size))

    def forward(self, x):
        w = self.weight
        if x.dim() == 1:
            x2d = x.unsqueeze(0)
        else:
            x2d = x
        M = x2d.shape[0]
        K = x2d.shape[1]
        N = w.shape[1]

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(max(M, N)))
        grid = (triton.cdiv(M, BLOCK_SIZE), triton.cdiv(N, BLOCK_SIZE))
        _mm_neg_kernel[grid](x2d, w, out, M, N, K, BLOCK_SIZE=BLOCK_SIZE)

        if x.dim() == 1:
            return out.squeeze(0)
        return out

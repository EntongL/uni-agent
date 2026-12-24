import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, Out, M, N, K,
                     TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    # each program handles one (batch, tile_m, tile_n)
    pid = tl.program_id(0)
    b = tl.program_id(1)
    num_m = tl.cdiv(M, TM)
    tile_id = pid % (num_m * tl.cdiv(N, TN))
    num_n = tl.cdiv(N, TN)
    tile_m = tile_id // num_n
    tile_n = tile_id % num_n

    rm = tile_m * TM + tl.arange(0, TM)
    rn = tile_n * TN + tl.arange(0, TN)
    x1_ptr = X1 + b * M * K
    x2_ptr = X2 + b * K * N

    acc = tl.zeros((TM, TN), dtype=Out.dtype)
    for k in range(0, tl.cdiv(K, TK)):
        rk = k * TK + tl.arange(0, TK)
        a = tl.load(x1_ptr + rm[:, None] * K + rk[None, :])
        bb = tl.load(x2_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, bb)

    out_ptr = Out + b * M * N
    acc = acc / 2.0
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc)


class ModelNew(torch.nn.Module):
    def forward(self, x1, x2):
        out = torch.empty((x1.shape[0], x1.shape[1], x2.shape[2]), dtype=x1.dtype, device=x1.device)
        B, M, K = x1.shape
        N = x2.shape[2]
        grid = (1, B)
        _bmm_div_kernel[grid](x1, x2, out, M, N, K, TM=M, TN=N, TK=K)
        return out

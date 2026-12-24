import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_kernel(X, S, OUT,
                      M, K, N, P,
                      TILE_N: tl.constexpr, TILE_P: tl.constexpr):
    # X: (M, K, N, P) contiguous. out[b, 0, n, p] = (1/K) * sum_k X[b,k,n,p] * S
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_p = tl.program_id(2)

    n_base = pid_n * TILE_N
    p_base = pid_p * TILE_P

    n_off = n_base + tl.arange(0, TILE_N)
    p_off = p_base + tl.arange(0, TILE_P)

    nmask = n_off < N
    pmask = p_off < P
    m2d = nmask[:, None] & pmask[None, :]

    base_b = pid_m * K * N * P

    acc = tl.zeros((TILE_N, TILE_P), dtype=X.dtype.element_ty)
    for k in range(K):
        src = X + base_b + k * (N * P) + n_off[:, None] * P + p_off[None, :]
        v = tl.load(src, mask=m2d, other=0.0)
        acc += v

    mean = acc / K.to(acc.dtype)

    s = tl.load(S)
    res = mean * s

    out = OUT + pid_m * N * P + n_off[:, None] * P + p_off[None, :]
    tl.store(out, res, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = int(num_features)
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        x = x.contiguous()
        M, K, N, P = x.shape
        K = int(K)
        N = int(N)
        P = int(P)

        out = torch.empty((M, 1, N, P), device=x.device, dtype=x.dtype)
        sdev = self.scalar_tensor.to(device=x.device)

        TILE_N = 32
        TILE_P = 32
        grid = (M, triton.cdiv(N, TILE_N), triton.cdiv(P, TILE_P))
        _mean_dim1_kernel[grid](x, sdev, out, M, K, N, P,
                                TILE_N=TILE_N, TILE_P=TILE_P)
        return out


def get_inputs():
    batch_size = 16
    num_features = 3
    x = torch.randn(batch_size, num_features, 256, 256)
    return [x]


def get_init_inputs():
    return [3]

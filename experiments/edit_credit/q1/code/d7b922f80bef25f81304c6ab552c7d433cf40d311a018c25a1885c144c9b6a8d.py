import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_ln_kernel(x_ptr, y_ptr, s_ptr, w_ptr, b_ptr,
                    M, eps,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = offs_m < M

    x = tl.load(x_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :])
    x = x.to(tl.float32)

    # torch.minimum(x, self.scale)  (self.scale is a scalar 2.0 broadcast)
    s = tl.load(s_ptr)
    x = tl.minimum(x, s.to(tl.float32))

    mean = tl.sum(x, 1) / BLOCK_N
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / BLOCK_N
    rstd = 1.0 / tl.sqrt(var + eps)
    xn = xc * rstd[:, None]

    w = tl.load(w_ptr + offs_n).to(tl.float32)
    b = tl.load(b_ptr + offs_n).to(tl.float32)
    out = xn * w[None, :] + b[None, :]

    tl.store(y_ptr + offs_m[:, None] * BLOCK_N + offs_n[None, :], out,
             mask=row_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, elementwise_affine):
        super().__init__()
        self.layer_norm = nn.LayerNorm(num_features, eps, elementwise_affine)
        self.scale = nn.Parameter(torch.tensor([2.0]))
        self.num_features = num_features
        self.eps = eps
        self.elementwise_affine = elementwise_affine

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        y = torch.empty_like(x)
        BM = 16
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BLOCK_N))
        _min_ln_kernel[grid](
            x, y, self.scale,
            self.layer_norm.weight, self.layer_norm.bias,
            M, self.eps,
            BLOCK_M=BM, BLOCK_N=BLOCK_N,
        )
        return y

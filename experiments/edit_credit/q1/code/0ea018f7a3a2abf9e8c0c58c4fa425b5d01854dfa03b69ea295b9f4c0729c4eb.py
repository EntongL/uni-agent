import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rowcol_linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                          M, N, K,
                          stride_xm, stride_xk,
                          stride_wn, stride_wk,
                          DO_SIGMOID: tl.constexpr, DO_PROD: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m
    offs_n = pid_n
    offs_k = tl.arange(0, BLOCK_K)

    x_row = tl.load(x_ptr + offs_m * stride_xm + offs_k * stride_xk,
                    mask=offs_k < K, other=0.0).to(tl.float32)
    w_col = tl.load(w_ptr + offs_n * stride_wn + offs_k * stride_wk,
                    mask=offs_k < K, other=0.0).to(tl.float32)

    acc = tl.dot(x_row[None, :], w_col[:, None])
    bias = tl.load(b_ptr + offs_n).to(tl.float32)
    acc = acc + bias
    y = tl.sigmoid(acc)

    if DO_PROD:
        prod = tl.sum(y, axis=1)
        tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty))
    else:
        tl.store(out_ptr + offs_m * N + offs_n, y.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        M, K = x.shape
        H = w1.shape[0]
        O = w2.shape[0]

        h1 = torch.empty((M, H), dtype=x.dtype, device=x.device)
        out = torch.empty((M,), dtype=x.dtype, device=x.device)

        _rowcol_linear_kernel[(M, H)](
            x, w1, b1, h1,
            M, H, K,
            x.stride(0), x.stride(1),
            w1.stride(0), w1.stride(1),
            DO_SIGMOID=True, DO_PROD=False,
            BLOCK_K=64, num_warps=4,
        )

        _rowcol_linear_kernel[(M, O)](
            h1, w2, b2, out,
            M, O, H,
            h1.stride(0), h1.stride(1),
            w2.stride(0), w2.stride(1),
            DO_SIGMOID=True, DO_PROD=True,
            BLOCK_K=32, num_warps=4,
        )
        return out

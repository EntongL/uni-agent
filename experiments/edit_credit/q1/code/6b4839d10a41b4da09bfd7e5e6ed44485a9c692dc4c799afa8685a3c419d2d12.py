import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, K1,
                  BLOCK_M: tl.constexpr, BLOCK_N1: tl.constexpr, BLOCK_N2: tl.constexpr,
                  BLOCK_K: tl.constexpr):
    # full chain in one program per m-tile:
    #   h1 = x @ w1.T + b1 ; s1 = sigmoid(h1)
    #   h2 = s1 @ w2.T + b2 ; out[m] = prod_i sigmoid(h2[m,i])
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n1 = tl.arange(0, BLOCK_N1)
    offs_n2 = tl.arange(0, BLOCK_N2)

    # h1 = x[M,K1] @ w1[BLOCK_N1,K1].T + b1
    acc1 = tl.zeros((BLOCK_M, BLOCK_N1), dtype=tl.float32)
    for k in range(0, K1, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K1
        x = tl.load(x_ptr + offs_m[:, None] * K1 + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        w1 = tl.load(w1_ptr + offs_n1[None, :] * K1 + offs_k[:, None],
                     mask=mask_k[:, None], other=0.0)
        acc1 += tl.dot(x, w1)
    b1 = tl.load(b1_ptr + offs_n1)
    s1 = tl.sigmoid(acc1 + b1[None, :])

    # h2 = s1[M,BLOCK_N1] @ w2[BLOCK_N2,BLOCK_N1].T + b2
    acc2 = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
    for k in range(0, BLOCK_N1, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < BLOCK_N1
        w2 = tl.load(w2_ptr + offs_n2[None, :] * BLOCK_N1 + offs_k[:, None],
                     mask=mask_k[:, None], other=0.0)
        acc2 += tl.dot(s1, w2)
    b2 = tl.load(b2_ptr + offs_n2)
    h2 = acc2 + b2[None, :]
    s = tl.sigmoid(h2)
    log_sum = tl.sum(tl.log(s + 1e-30), axis=1)
    prod = tl.exp(log_sum)
    tl.store(out_ptr + offs_m, prod.to(out_ptr.dtype.element_ty), mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size
        dev = x.device

        out = torch.empty((M,), device=dev, dtype=x.dtype)

        BM, BK = 32, 32
        _fused_kernel[(triton.cdiv(M, BM),)](
            x, self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias, out,
            M, K1,
            BLOCK_M=BM, BLOCK_N1=N1, BLOCK_N2=N2, BLOCK_K=BK,
            num_warps=4,
        )
        return out

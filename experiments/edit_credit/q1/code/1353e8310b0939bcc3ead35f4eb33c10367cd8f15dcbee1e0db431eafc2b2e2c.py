import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                  M, N, I,
                  BM: tl.constexpr, BN: tl.constexpr, BI: tl.constexpr):
    # out = logical_and(tanh(x @ w1.T + b1) @ w2.T + b2 > 0, < 1)
    # x: (M, N) float  w1: (I, N)  b1: (I,)  w2: (N, I)  b2: (N,)
    # out: (M, N) bool
    # Fixed grid of programs; loop tiles with tl.num_programs(0).
    num_n = tl.cdiv(N, BN)
    num_m = tl.cdiv(M, BM)
    total = num_m * num_n
    npg = tl.num_programs(0)

    for t in range(tl.program_id(0), total, npg):
        pid_m = t // num_n
        pid_n = t % num_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        # h1 = tanh(x @ w1.T + b1)  -> (BM, I)
        # Accumulate in float64 then round to float32 to match torch's
        # float32 linear/tanh numerics, so the boolean threshold below is
        # bit-exact against the reference (boolean outputs are discontinuous).
        h1 = tl.zeros((BM, BI), dtype=tl.float64)
        for i in range(0, I, BI):
            offs_i = i + tl.arange(0, BI)
            mask_i = offs_i < I
            a = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :],
                        mask=mask_m[:, None] & mask_n[None, :], other=0.0)
            # w1 is (I, N); load (BM, BI) block w1[offs_n, offs_i]
            w1t = tl.load(w1_ptr + offs_i[:, None] * N + offs_n[None, :],
                          mask=mask_i[:, None] & mask_n[None, :], other=0.0)
            b1 = tl.load(b1_ptr + offs_i, mask=mask_i, other=0.0)
            h1 += tl.dot(a.to(tl.float64), w1t.to(tl.float64)) + b1.to(tl.float64)[None, :]
        h1 = (tl.math.tanh(h1).to(tl.float32)).to(tl.float64)

        # h2 = h1 @ w2.T + b2  -> (BM, BN)
        acc = tl.zeros((BM, BN), dtype=tl.float64)
        for i in range(0, I, BI):
            offs_i = i + tl.arange(0, BI)
            mask_i = offs_i < I
            # w2 is (N, I); load (BI, BN) block w2[offs_i, offs_n]
            w2t = tl.load(w2_ptr + offs_i[:, None] * I + offs_n[None, :],
                          mask=mask_i[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(h1, w2t.to(tl.float64))
        bias = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc + bias.to(tl.float64)[None, :]

        res = (acc > 0) & (acc < 1)
        tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :],
                 res.to(out_ptr.dtype.element_ty),
                 mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        # Match reference: fc1, tanh, fc2, logical_and(x>0, x<1)
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        dev = x.device
        x2 = x.reshape(-1, self.input_size)
        M, N = x2.shape
        I = self.intermediate_size

        out = torch.empty(M, N, device=dev, dtype=torch.bool)
        _fused_kernel[(256,)](
            x2, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, out,
            M, N, I, BM=32, BN=32, BI=32, num_warps=4,
        )
        return out

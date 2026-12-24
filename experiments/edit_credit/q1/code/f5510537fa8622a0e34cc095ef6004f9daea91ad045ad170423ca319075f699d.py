import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K, H, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """
    Fused kernel: out = (softplus(x @ W1^T + b1) @ W2^T + b2)
    x: (M, K), W1: (H, K), b1: (H,), W2: (N, H), b2: (N,)
    out: (M, N)
    Each program handles BM rows and BN cols of output.
    Uses element-wise ops (no tl.dot) for compatibility.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_type)

    # Loop over hidden dimension h
    for h in range(H):
        # Compute inner = sum_k x[m,k] * W1[h,k] + b1[h] for each m
        b1_h = tl.load(b1_ptr + h)
        h_inner = tl.zeros((BM,), dtype=x_ptr.dtype.element_type)
        for k in range(K):
            x_col = tl.load(x_ptr + offs_m * K + k, mask=mask_m, other=0.0)
            w1_hk = tl.load(w1_ptr + h * K + k)
            h_inner += x_col * w1_hk

        # softplus
        h_inner = h_inner + b1_h
        h_inner = tl.log(1.0 + tl.exp(h_inner))

        # Accumulate: out[m,n] += h_inner[m] * W2[n,h]
        w2_nh = tl.load(w2_ptr + offs_n * H + h, mask=mask_n, other=0.0)
        acc += h_inner[:, None] * w2_nh[None, :]

    # Add bias2
    b2_vals = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
    acc += b2_vals[None, :]

    # Store
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        N = self.output_size

        x_contig = x.contiguous()
        w1 = self.linear1.weight.contiguous()   # (H, K)
        b1 = self.linear1.bias.contiguous()     # (H,)
        w2 = self.linear2.weight.contiguous()   # (N, H)
        b2 = self.linear2.bias.contiguous()     # (N,)

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](
            x_contig, w1, b1, w2, b2, out,
            M, K, H, N,
            BM=BM, BN=BN,
        )
        return out

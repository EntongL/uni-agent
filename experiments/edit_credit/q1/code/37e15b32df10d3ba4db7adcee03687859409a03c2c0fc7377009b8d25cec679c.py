import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softplus_two_linear_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K, H, N,
    BM: tl.constexpr, BK: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Step 1: Compute h = softplus(x @ W1^T + b1)
    # x: (M, K), W1: (H, K) -> x @ W1^T is (M, H)
    # We compute for all H at once since H is small (64)
    offs_h = tl.arange(0, BH)
    mask_h = offs_h < H

    # Load x tile: (BM, BK) where BK >= K
    offs_k = tl.arange(0, BK)
    mask_k = offs_k < K
    x_mask = mask_m[:, None] & mask_k[None, :]
    x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=x_mask, other=0.0)

    # Load W1 tile: (BH, BK) -> W1[h, k]
    w1_mask = mask_h[:, None] & mask_k[None, :]
    w1_tile = tl.load(w1_ptr + offs_h[:, None] * K + offs_k[None, :], mask=w1_mask, other=0.0)

    # h_raw = x @ W1^T : (BM, BH)
    h_raw = tl.dot(x_tile, tl.trans(w1_tile))

    # Add bias1
    b1_tile = tl.load(b1_ptr + offs_h, mask=mask_h, other=0.0)
    h_raw += b1_tile[None, :]

    # softplus
    h_act = tl.log(1.0 + tl.exp(h_raw))

    # Step 2: Compute out = h_act @ W2^T + b2
    # W2: (N, H) -> W2^T is (H, N)
    # out[m, n] = sum_h h_act[m, h] * W2[n, h] + b2[n]
    # We need h_act (BM, BH) and W2 (BN, BH)
    # out_tile = h_act @ W2^T : (BM, BN)

    # Load W2 tile: (BN, BH) -> W2[n, h]
    w2_mask = mask_n[:, None] & mask_h[None, :]
    w2_tile = tl.load(w2_ptr + offs_n[:, None] * H + offs_h[None, :], mask=w2_mask, other=0.0)

    # out = h_act @ W2^T
    out_tile = tl.dot(h_act, tl.trans(w2_tile))

    # Add bias2
    b2_tile = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0)
    out_tile += b2_tile[None, :]

    # Store
    out_mask = mask_m[:, None] & mask_n[None, :]
    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, out_tile, mask=out_mask)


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

        # Block sizes - must be powers of 2 and >= 16 for tl.dot
        BM = max(triton.next_power_of_2(M), 16)
        BK = max(triton.next_power_of_2(K), 16)
        BH = max(triton.next_power_of_2(H), 16)
        BN = max(triton.next_power_of_2(N), 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_softplus_two_linear_kernel[grid](
            x_contig, w1, b1, w2, b2, out,
            M, K, H, N,
            BM=BM, BK=BK, BH=BH, BN=BN,
        )
        return out

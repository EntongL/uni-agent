import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fc1_tanh_fc2_logical_and(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    h_scratch_ptr,
    out_ptr,
    M,
    K,
    H,
    N,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Fused single-kernel: out = ( (tanh(x @ W1^T + b1)) @ W2^T + b2 )
    # final elementwise: logical_and(z > 0, z < 1) -> bool
    # x:(M,K), W1:(H,K), b1:(H,), W2:(N,H), b2:(N,), out:(M,N) bool
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(N, BN)

    for tile in range(pid, M * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < N

        # --- hidden = tanh(x @ W1^T + b1)  -> global scratch (M, H) ---
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            acc = tl.zeros((BM, BH), dtype=tl.float32)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                mask_k = offs_k < K
                x = tl.load(
                    x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                w1 = tl.load(
                    w1_ptr + offs_h[:, None] * K + offs_k[None, :],
                    mask=mask_h[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(x, tl.trans(w1))
            bias1 = tl.load(b1_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc = acc + bias1[None, :]
            # tanh(z) = (e^z - e^-z) / (e^z + e^-z)
            e2 = tl.exp(2.0 * acc)
            acc = (e2 - 1.0) / (e2 + 1.0)
            tl.store(
                h_scratch_ptr + offs_m[:, None] * H + offs_h[None, :],
                acc,
                mask=mask_m[:, None] & mask_h[None, :],
            )

        # --- out = hidden @ W2^T + b2  (BM, BN) ---
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            h = tl.load(
                h_scratch_ptr + offs_m[:, None] * H + offs_h[None, :],
                mask=mask_m[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            w2 = tl.load(
                w2_ptr + offs_n[:, None] * H + offs_h[None, :],
                mask=mask_n[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            acc2 += tl.dot(h, tl.trans(w2))

        bias2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc2 = acc2 + bias2[None, :]

        # logical_and(z > 0, z < 1)
        out = (acc2 > 0.0) & (acc2 < 1.0)
        tl.store(
            out_ptr + offs_m[:, None] * N + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = x.reshape(-1)
        K = x.shape[0]
        M = 1
        H = self.fc1.out_features
        N = self.fc2.out_features
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)
        if M == 0 or N == 0 or K == 0 or H == 0:
            return out

        hidden = torch.empty((M, H), dtype=torch.float32, device=x.device)
        BM = 32
        BH = 32
        BN = 32
        BK = 32
        grid = (256,)
        _fused_fc1_tanh_fc2_logical_and[grid](
            x,
            self.fc1.weight,
            self.fc1.bias,
            self.fc2.weight,
            self.fc2.bias,
            hidden,
            out,
            M,
            K,
            H,
            N,
            BM=BM,
            BH=BH,
            BN=BN,
            BK=BK,
        )
        return out

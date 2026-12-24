import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tan_linear(
    x_ptr,
    w1_ptr,
    b1_ptr,
    w2_ptr,
    b2_ptr,
    out_ptr,
    M,
    K: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
):
    # Fused: out = fc2( minimum(tan(fc1(x)), 0.5) )
    #   fc1: x (M,K) @ W1^T (K,H) + b1  ->  z (M,H)
    #   tan_clamp: minimum(tan(z), 0.5) ->  s (M,H)
    #   fc2: s (M,H) @ W2^T (H,K) + b2  ->  out (M,K)
    # W1: (H, K), b1: (H,), W2: (K, H), b2: (K,)
    # K and H are padded to BK and BH (powers of two) for tl.dot.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    num_n = tl.cdiv(K, BN)

    for tile in range(pid, M * num_n, npg):
        pid_m = tile // num_n
        pid_n = tile % num_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_m = offs_m < M
        mask_n = offs_n < K

        # ---- fc1: compute z (BM, H) ----
        z = tl.zeros((BM, H), dtype=tl.float32)
        for h0 in tl.static_range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            w1 = tl.load(
                w1_ptr + offs_h[:, None] * K + tl.arange(0, BK)[None, :],
                mask=mask_h[:, None] & (tl.arange(0, BK)[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            x = tl.load(
                x_ptr + offs_m[:, None] * K + tl.arange(0, BK)[None, :],
                mask=mask_m[:, None] & (tl.arange(0, BK)[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            z = z + tl.dot(x, tl.trans(w1))
        b1 = tl.load(b1_ptr + tl.arange(0, H), mask=tl.arange(0, H) < H, other=0.0).to(tl.float32)
        z = z + b1[None, :]

        # ---- tan + clamp ----
        s = tl.minimum(tl.sin(z) / tl.cos(z), 0.5)

        # ---- fc2: out (BM, K) = s (BM,H) @ W2^T (H,K) + b2 ----
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        h_axis = tl.arange(0, H)
        for h0 in tl.static_range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            s_tile = tl.where(
                (h_axis[None, :] >= h0) & (h_axis[None, :] < h0 + BH),
                s,
                0.0,
            )
            w2 = tl.load(
                w2_ptr + offs_n[:, None] * H + offs_h[None, :],
                mask=mask_n[:, None] & mask_h[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(s_tile, tl.trans(w2))
        b2 = tl.load(b2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + b2[None, :]

        out = acc.to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * K + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _init_linear(weight, bias):
    k = 1.0 / (weight.shape[1] ** 0.5)
    torch.nn.init.uniform_(weight, -k, k)
    torch.nn.init.uniform_(bias, -k, k)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc1_weight = nn.Parameter(torch.empty(hidden_size, input_size, dtype=torch.float32))
        self.fc1_bias = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        self.fc2_weight = nn.Parameter(torch.empty(input_size, hidden_size, dtype=torch.float32))
        self.fc2_bias = nn.Parameter(torch.empty(input_size, dtype=torch.float32))
        _init_linear(self.fc1_weight, self.fc1_bias)
        _init_linear(self.fc2_weight, self.fc2_bias)

    def forward(self, x):
        M, K = x.shape
        H = self.hidden_size
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        if M == 0 or K == 0 or H == 0:
            return out
        BM = 32
        BN = 32
        BK = max(16, triton.next_power_of_2(K))
        BH = max(16, triton.next_power_of_2(H))
        grid = (256,)
        _fused_tan_linear[grid](
            x,
            self.fc1_weight,
            self.fc1_bias,
            self.fc2_weight,
            self.fc2_bias,
            out,
            M,
            K,
            H,
            BM=BM,
            BN=BN,
            BK=BK,
            BH=BH,
        )
        return out

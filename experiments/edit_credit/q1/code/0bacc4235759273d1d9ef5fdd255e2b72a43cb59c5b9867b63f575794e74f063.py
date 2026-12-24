import torch
import triton
import triton.language as tl


@triton.jit
def _fused_linear_log2_linear_kernel(
    X, W1, B1, W2, B2, Out,
    M, K, N1, N2,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # Fused: out = Linear2(log2(abs(Linear1(x)) + 1e-6))
    # X: (M, K), W1: (N1, K), B1: (N1,), W2: (N2, N1), B2: (N2,)
    # Out: (M, N2)
    # Each program handles one row of X and all N2 outputs
    # This avoids tl.dot entirely, using element-wise ops only

    pid_m = tl.program_id(0)  # row index
    pid_n2 = tl.program_id(1)  # which chunk of N2

    offs_n2 = pid_n2 * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, K)
    offs_n1 = tl.arange(0, N1)

    # Load x row: (K,)
    x_row = tl.load(X + pid_m * K + offs_k)  # (K,)

    # Compute linear1: y1[n1] = sum_k x[k] * W1[n1, k] + B1[n1]
    # W1 is (N1, K), so W1[n1, k] = W1[n1*K + k]
    # We need y1 for all N1 elements: (N1,)
    # y1[n1] = dot(x_row, W1[n1, :]) + B1[n1]
    # Load W1 as (N1, K)
    w1_ptrs = W1 + offs_n1[:, None] * K + offs_k[None, :]  # (N1, K)
    w1_tile = tl.load(w1_ptrs)  # (N1, K)

    # y1[n1] = sum_k x_row[k] * w1_tile[n1, k]
    # x_row: (K,), w1_tile: (N1, K)
    # broadcast: x_row[None, :] * w1_tile -> (N1, K), sum over axis=1
    y1 = tl.sum(w1_tile * x_row[None, :], axis=1)  # (N1,)

    # Add bias
    b1_vals = tl.load(B1 + offs_n1)  # (N1,)
    y1 += b1_vals  # (N1,)

    # Apply log2(abs(y1) + 1e-6)
    y1_act = tl.log2(tl.abs(y1) + 1e-6)  # (N1,)

    # Compute linear2: out[n2] = sum_n1 y1_act[n1] * W2[n2, n1] + B2[n2]
    # W2 is (N2, N1), so W2[n2, n1] = W2[n2*N1 + n1]
    # We need out for BN elements of N2
    w2_ptrs = W2 + offs_n2[:, None] * N1 + offs_n1[None, :]  # (BN, N1)
    w2_tile = tl.load(w2_ptrs)  # (BN, N1)

    # out[n2] = sum_n1 y1_act[n1] * w2_tile[n2, n1]
    # y1_act: (N1,), w2_tile: (BN, N1)
    out_tile = tl.sum(w2_tile * y1_act[None, :], axis=1)  # (BN,)

    # Add bias
    b2_vals = tl.load(B2 + offs_n2)  # (BN,)
    out_tile += b2_vals

    # Store
    out_ptrs = Out + pid_m * N2 + offs_n2
    tl.store(out_ptrs, out_tile)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = torch.nn.ModuleDict(
            {"linear1": torch.nn.Linear(in_features, out_features),
             "linear2": torch.nn.Linear(out_features, out_features)}
        )

    def forward(self, x):
        M, K = x.shape
        N1 = self.module_dict["linear1"].out_features
        N2 = self.module_dict["linear2"].out_features

        W1 = self.module_dict["linear1"].weight.contiguous()
        b1 = self.module_dict["linear1"].bias.contiguous()
        W2 = self.module_dict["linear2"].weight.contiguous()
        b2 = self.module_dict["linear2"].bias.contiguous()
        x = x.contiguous()

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BN = 256  # process all N2 at once (N2=256)
        grid = (M, triton.cdiv(N2, BN))
        _fused_linear_log2_linear_kernel[grid](
            x, W1, b1, W2, b2, out,
            M, K, N1, N2,
            BM=1, BN=BN,
        )

        return out

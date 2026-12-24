import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_fc1_softplus_div_fc2_kernel(
    X, W1, B1, W2, B2, OUT,
    M, N1, K1, N2,
    BM: tl.constexpr, BN1: tl.constexpr, BK1: tl.constexpr,
    BN2: tl.constexpr, BK2: tl.constexpr,
):
    """
    Fused kernel: out = fc2(softplus(fc1(x)) / 2.0)
    X: (M, K1), W1: (N1, K1), B1: (N1,), W2: (N2, N1), B2: (N2,)
    OUT: (M, N2)
    Each program computes a (BM, BN2) tile of OUT.
    We loop over N1 in chunks of BN1 to compute the hidden layer, apply softplus/div,
    then accumulate into the output GEMM.
    """
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n2 = pid_n2 * BN2 + tl.arange(0, BN2)

    # We need to compute: out[m, n2] = sum_n1( h[m,n1] * W2[n2, n1] ) + B2[n2]
    # where h[m, n1] = softplus(sum_k1(X[m,k1]*W1[n1,k1]) + B1[n1]) / 2.0
    #
    # Strategy: loop over n1 in tiles of BN1, compute h tile, then multiply with W2 tile and accumulate.

    acc_out = tl.zeros((BM, BN2), dtype=X.dtype.element_ty)

    for n1_start in range(0, N1, BN1):
        offs_n1 = n1_start + tl.arange(0, BN1)

        # Compute h_tile = softplus(X @ W1[n1_tile].T + B1[n1_tile]) / 2.0
        # h_tile shape: (BM, BN1)
        acc_h = tl.zeros((BM, BN1), dtype=X.dtype.element_ty)
        for k1_start in range(0, K1, BK1):
            offs_k1 = k1_start + tl.arange(0, BK1)
            # Load X tile: (BM, BK1)
            x_ptrs = X + offs_m[:, None] * K1 + offs_k1[None, :]
            x_tile = tl.load(x_ptrs)
            # Load W1 tile: (BN1, BK1) -> we need W1[n1, k1]
            w1_ptrs = W1 + offs_n1[:, None] * K1 + offs_k1[None, :]
            w1_tile = tl.load(w1_ptrs)
            # acc_h += x_tile @ w1_tile.T
            acc_h += tl.dot(x_tile, tl.trans(w1_tile))

        # Add bias
        b1_tile = tl.load(B1 + offs_n1)
        acc_h += b1_tile[None, :]

        # softplus: max(x,0) + log1p(exp(-|x|))
        sp = tl.maximum(acc_h, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(acc_h)))
        h_tile = sp / 2.0  # (BM, BN1)

        # Now accumulate: out += h_tile @ W2[n2_tile, n1_tile]
        # W2 is (N2, N1), so W2[n2, n1] gives us the weight
        # We need: sum_n1 h[m, n1] * W2[n2, n1]
        # Load W2 tile: (BN2, BN1)
        w2_ptrs = W2 + offs_n2[:, None] * N1 + offs_n1[None, :]
        w2_tile = tl.load(w2_ptrs)  # (BN2, BN1)
        # acc_out += h_tile.T @ w2_tile.T ... no
        # acc_out[m, n2] += sum_n1 h[m, n1] * W2[n2, n1]
        # = (h_tile @ W2_tile.T)[m, n2] where W2_tile is (BN2, BN1)
        # So we need h_tile (BM, BN1) @ W2_tile.T (BN1, BN2)
        acc_out += tl.dot(h_tile, tl.trans(w2_tile))

    # Add bias2
    b2_tile = tl.load(B2 + offs_n2)
    acc_out += b2_tile[None, :]

    # Store
    out_ptrs = OUT + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(out_ptrs, acc_out)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M, K1 = x.shape
        N1 = self.hidden_size
        N2 = self.output_size

        x = x.contiguous()
        w1 = self.fc1.weight.contiguous()   # (N1, K1)
        b1 = self.fc1.bias.contiguous()     # (N1,)
        w2 = self.fc2.weight.contiguous()   # (N2, N1)
        b2 = self.fc2.bias.contiguous()     # (N2,)

        out = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 64
        BN1 = 64
        BK1 = 32
        BN2 = 64
        BK2 = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN2))
        _fused_fc1_softplus_div_fc2_kernel[grid](
            x, w1, b1, w2, b2, out,
            M, N1, K1, N2,
            BM=BM, BN1=BN1, BK1=BK1,
            BN2=BN2, BK2=BK2,
        )

        return out

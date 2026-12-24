import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X, W1, B1, W2, B2, Y,
                  M, N1, K1, N2, K2,
                  BM: tl.constexpr, BN: tl.constexpr, BK1: tl.constexpr, BK2: tl.constexpr):
    # Fused: y1 = X @ W1.T + B1; y2 = log2(abs(y1) + 1e-6); Y = y2 @ W2.T + B2
    # X: (M, K1), W1: (N1, K1), B1: (N1,)
    # W2: (N2, K2), B2: (N2,), where K2 = N1
    # Y: (M, N2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)  # over N2

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n2 = pid_n * BN + tl.arange(0, BN)

    # We need to compute Y[offs_m, offs_n2] = sum_k2 (y2[offs_m, k2] * W2[offs_n2, k2]) + B2[offs_n2]
    # where y2[offs_m, k2] = log2(abs(y1[offs_m, k2]) + 1e-6)
    # and y1[offs_m, k2] = sum_k1 (X[offs_m, k1] * W1[k2, k1]) + B1[k2]

    # Strategy: loop over k2 in tiles of BK2, and for each k2 tile, compute y1 tile (BM, BK2)
    # then apply log2_abs, then accumulate into Y tile (BM, BN)

    offs_k2 = tl.arange(0, BK2)
    offs_k1 = tl.arange(0, BK1)

    # W2 tile pointers: W2 is (N2, K2), we need W2[offs_n2, offs_k2] -> (BN, BK2)
    w2_base = W2 + offs_n2[:, None] * K2 + offs_k2[None, :]

    acc_y = tl.zeros((BM, BN), dtype=tl.float32)

    for k2_start in range(0, N1, BK2):
        current_k2 = k2_start + offs_k2  # (BK2,)

        # Compute y1 tile: (BM, BK2) = X[:, k1] @ W1[k2_tile, k1].T + B1[k2_tile]
        # W1 is (N1, K1), so W1[current_k2, :] is (BK2, K1)
        # We need: sum over k1 of X[offs_m, k1] * W1[current_k2, k1]
        # = (X_tile (BM, BK1)) @ (W1_tile (BK2, BK1)).T -> (BM, BK2)

        y1_acc = tl.zeros((BM, BK2), dtype=tl.float32)
        x_ptrs = X + offs_m[:, None] * K1 + offs_k1[None, :]
        w1_ptrs = W1 + current_k2[:, None] * K1 + offs_k1[None, :]

        for k1_start in range(0, K1, BK1):
            x_tile = tl.load(x_ptrs)  # (BM, BK1)
            w1_tile = tl.load(w1_ptrs)  # (BK2, BK1)
            y1_acc = tl.dot(x_tile, tl.trans(w1_tile), y1_acc, input_precision="ieee")
            x_ptrs += BK1
            w1_ptrs += BK1

        # Add bias1
        b1_tile = tl.load(B1 + current_k2)  # (BK2,)
        y1_acc += b1_tile[None, :]

        # Apply log2(abs(.) + 1e-6)
        y2_tile = tl.log2(tl.abs(y1_acc) + 1e-6)  # (BM, BK2)

        # Load W2 tile: (BN, BK2)
        w2_tile = tl.load(W2 + offs_n2[:, None] * K2 + current_k2[None, :])  # (BN, BK2)

        # Accumulate: acc_y += y2_tile @ W2_tile.T
        # y2_tile: (BM, BK2), W2_tile.T: (BK2, BN)
        acc_y = tl.dot(y2_tile, tl.trans(w2_tile), acc_y, input_precision="ieee")

    # Add bias2
    b2_tile = tl.load(B2 + offs_n2)  # (BN,)
    acc_y += b2_tile[None, :]

    # Store
    y_ptrs = Y + offs_m[:, None] * N2 + offs_n2[None, :]
    tl.store(y_ptrs, acc_y)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.module_dict = nn.ModuleDict(
            {"linear1": nn.Linear(in_features, out_features), "linear2": nn.Linear(out_features, out_features)}
        )
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        M, K1 = x.shape  # 64, 128
        N1 = self.out_features  # 256
        N2 = self.out_features  # 256
        K2 = N1  # 256

        W1 = self.module_dict["linear1"].weight.contiguous()  # (N1, K1) = (256, 128)
        b1 = self.module_dict["linear1"].bias.contiguous()    # (N1,)
        W2 = self.module_dict["linear2"].weight.contiguous()  # (N2, K2) = (256, 256)
        b2 = self.module_dict["linear2"].bias.contiguous()    # (N2,)

        x_contig = x.contiguous()
        Y = torch.empty((M, N2), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        BK1 = 32
        BK2 = 32

        grid = (triton.cdiv(M, BM), triton.cdiv(N2, BN))
        _fused_kernel[grid](x_contig, W1, b1, W2, b2, Y,
                            M, N1, K1, N2, K2,
                            BM=BM, BN=BN, BK1=BK1, BK2=BK2)

        return Y

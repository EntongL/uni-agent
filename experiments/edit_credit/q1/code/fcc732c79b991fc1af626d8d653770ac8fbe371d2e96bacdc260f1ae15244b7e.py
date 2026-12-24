import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(X_ptr, W1_ptr, B1_ptr, W2_ptr, B2_ptr, Y_ptr,
                  M, K1, K2,
                  cmin, cmax,
                  H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_h = tl.arange(0, H)
    m_mask = offs_m < M
    n_mask = offs_n < N

    # ---- Linear1: h[m, :] = relu(x[m, :] @ W1.T + B1)  (full K1 reduce) ----
    x_ptrs = X_ptr + offs_m[:, None] * K1 + tl.arange(0, BK)[None, :]
    w1_ptrs = W1_ptr + offs_h[:, None] * K1 + tl.arange(0, BK)[None, :]
    h_acc = tl.zeros((BM, H), dtype=tl.float32)
    for _ in range(0, K1, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w1_ptrs, mask=(offs_h < H)[:, None], other=0.0)
        h_acc = tl.dot(a, tl.trans(b), h_acc)
        x_ptrs += BK
        w1_ptrs += BK
    b1 = tl.load(B1_ptr + offs_h, mask=(offs_h < H), other=0.0)
    h_acc = tl.maximum(h_acc + b1[None, :], 0.0)

    # ---- Linear2: y[m, n] = clamp(h[m, :] @ W2.T + B2)  (full K2 reduce) ----
    # W2 is (K2, K1); we need W2[n, k] = W2_ptr[n*K1 + k] for k in [0, K2).
    h_ptrs = h_acc[:, :, None] + tl.arange(0, BK)[None, None, :]  # (BM, H, BK)
    w2_ptrs = W2_ptr + offs_n[:, None] * K1 + tl.arange(0, BK)[None, :]
    y_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K2, BK):
        hb = tl.load(h_ptrs, mask=(offs_h < H)[None, :, None], other=0.0)
        wb = tl.load(w2_ptrs, mask=n_mask[:, None], other=0.0)
        y_acc = tl.dot(hb, tl.trans(wb), y_acc)
        h_ptrs += BK
        w2_ptrs += BK
    b2 = tl.load(B2_ptr + offs_n, mask=n_mask, other=0.0)
    y_acc = y_acc + b2[None, :]
    y_acc = tl.minimum(tl.maximum(y_acc, cmin), cmax)

    y_ptrs = Y_ptr + offs_m[:, None] * K2 + offs_n[None, :]
    tl.store(y_ptrs, y_acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)

    def forward(self, x):
        l1 = self.module_dict["linear1"]
        l2 = self.module_dict["linear2"]

        x2d = x.reshape(-1, x.shape[-1])
        M, K1 = x2d.shape
        W1 = l1.weight
        H = W1.shape[0]
        B1 = l1.bias
        W2 = l2.weight
        K2 = W2.shape[1]
        B2 = l2.bias

        out = torch.empty((M, K2), dtype=x2d.dtype, device=x2d.device)
        grid = (triton.cdiv(M, 32), triton.cdiv(K2, 32))
        _fused_kernel[grid](x2d, W1, B1, W2, B2, out,
                            M, K1, K2,
                            self.clamp_min, self.clamp_max,
                            H=H, BM=32, BN=32, BK=32)
        return out.reshape(x.shape)

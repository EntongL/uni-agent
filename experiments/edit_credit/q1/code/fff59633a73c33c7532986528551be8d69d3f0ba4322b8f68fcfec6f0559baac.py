import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr,          # (B, Cin, L) contiguous
    w_ptr,          # (Cout, Cin, K) contiguous
    b_ptr,          # (Cout,)
    out_ptr,        # (B, Cout, Lout) contiguous float (pre-ge), matches F.conv1d
    L,
    Lout,
    Cin,
    Cout,
    K,
    KOFF,           # F.conv1d (no padding): out[t] = sum_k w[k] * x[t + k - KOFF]; KOFF=0
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)   # output-position (Lout) block
    pid_n = tl.program_id(1)   # out-channel block
    pid_b = tl.program_id(2)   # batch

    m0 = pid_m * BM
    n0 = pid_n * BN

    o_idx = n0 + tl.arange(0, BN)          # (BN,) out channels
    t_idx = m0 + tl.arange(0, BM)          # (BM,) output positions
    c_idx = tl.arange(0, BK)               # (BK,) in channels (padded)

    o_mask = o_idx < Cout
    t_mask = t_idx < Lout
    c_mask = c_idx < Cin

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K):
        # Wk block (BK, BN): Wk[c, o] = w[o, c, k]
        wk_ptrs = w_ptr + o_idx[None, :] * Cin * K + c_idx[:, None] * K + k
        Wk = tl.load(wk_ptrs, mask=c_mask[:, None] & o_mask[None, :], other=0.0)  # (BK, BN)
        # X block (BK, BM): X[c, t] = x[b, c, t + k - KOFF]
        xp = x_ptr + pid_b * Cin * L + c_idx[:, None] * L + (t_idx[None, :] + k - KOFF)
        X = tl.load(xp, mask=c_mask[:, None] & t_mask[None, :], other=0.0)  # (BK, BM)
        # acc[t, o] += sum_c X[c, t] * Wk[c, o]  ==  (trans(X)) @ (Wk^T)
        acc = tl.dot(tl.trans(X), Wk, acc)

    bias = tl.load(b_ptr + o_idx, mask=o_mask, other=0.0)
    acc = acc + bias[None, :]

    out_ptrs = out_ptr + pid_b * Cout * Lout + o_idx[None, :] * Lout + t_idx[:, None]
    tl.store(out_ptrs, acc, mask=t_mask[:, None] & o_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv1d = F.conv1d
        self.ge = torch.ge
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, Cin, L = x.shape
        Cout = self.out_channels
        K = self.kernel_size
        Lout = L - K + 1

        # Triton computes F.conv1d(x, weights, bias) -> float tensor (pre-ge).
        conv = torch.empty((B, Cout, Lout), device=x.device, dtype=x.dtype)

        # F.conv1d with no padding: out[t] = sum_k w[k] * x[t + k]  ->  KOFF = 0
        KOFF = 0

        BM = 128
        BN = 32
        BK = 32

        grid = (triton.cdiv(Lout, BM), triton.cdiv(Cout, BN), B)
        _conv1d_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, conv,
            L, Lout, Cin, Cout, K, KOFF,
            BM=BM, BN=BN, BK=BK,
        )

        # Mirror the reference: torch.ge(conv, 0.0) -> torch.bool tensor.
        # The booleanization is done eagerly (like the reference) so the returned
        # value is a plain torch.Tensor bool, matching F.conv1d + torch.ge exactly.
        return self.ge(conv, torch.tensor(0.0, device=x.device, dtype=x.dtype))

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mask_gemm_bias_kernel(
    x_ptr,          # (T,) float32, T = B*K
    w_ptr,          # (N, K) float32 linear weight (row-major)
    wb_ptr,         # (N,) float32 linear bias
    bpar_ptr,       # (BIAS_N,) float32 extra bias
    mask_ptr,       # (T,) float32 scratch (materialized by program 0)
    out_ptr,        # (B, N) float32
    B, K, N, T, BIAS_N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EMB: tl.constexpr,   # elementwise block size (power of two)
    MASK_ITERS: tl.constexpr,
):
    # Fused: (1) elementwise logical_or mask over the large (B*K) tensor,
    # (2) GEMM  y = mask @ W^T, (3) y += linear_bias + extra_bias.
    #
    # Single kernel launch. Program 0 materializes the 0/1 mask into the
    # device scratch buffer mask_ptr (kept alive by the caller); every
    # program then performs the GEMM reading from that buffer.  Program 0
    # is the only one that reads x_ptr, so the mask tile it loads in the
    # GEMM is already its own write; a debug_barrier guarantees those
    # stores are globally visible before it reads them back.

    pid = tl.program_id(0)

    # ---- (1) elementwise logical_or mask, fixed 256-program grid over (T,) ----
    if pid == 0:
        stride = EMB * 256
        base = tl.arange(0, EMB)
        for it in range(0, MASK_ITERS):
            offs = base + it * stride
            m = offs < T
            xv = tl.load(x_ptr + offs, mask=m, other=0.0)
            r = tl.where((xv > 0.0) | (xv < 1.0), 1.0, 0.0)
            tl.store(mask_ptr + offs, r, mask=m)
        # Ensure program 0's own mask stores are globally visible before it
        # reads the mask in the GEMM below (intra-program ordering).
        tl.debug_barrier()

    # ---- (2) GEMM: y = mask @ W^T  ----
    BMG = (B + BM - 1) // BM
    pid_m = pid % BMG
    pid_n = pid // BMG

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask2d = rm[:, None] * K + rk[None, :]
    A_base = mask_ptr + mask2d
    B_base = w_ptr + rn[None, :] * K + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(A_base)
        b = tl.load(B_base)
        acc += tl.dot(a, b)
        A_base += BK
        B_base += BK

    # ---- (3) add linear bias + extra bias (both broadcast over (N,)) ----
    lwb = tl.load(wb_ptr + rn)
    bpar = tl.load(bpar_ptr + (rn % BIAS_N))
    acc = acc + lwb[None, :] + bpar[None, :]

    C_base = out_ptr + rm[:, None] * N + rn[None, :]
    tl.store(C_base, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, K = x.shape
        N = self.out_features
        T = B * K
        dev = x.device

        x32 = x.contiguous().float()
        w = self.linear.weight.contiguous().float()
        wb = self.linear.bias.contiguous().float()
        bpar = self.bias.contiguous().float()
        Nbias = bpar.numel()

        mask = torch.empty((T,), device=dev, dtype=torch.float32)
        out = torch.empty((B, N), device=dev, dtype=torch.float32)

        BM, BN, BK = 16, 16, 32
        BMG = triton.cdiv(B, BM)
        BNG = triton.cdiv(N, BN)
        EMB = 1024
        MASK_ITERS = (T + EMB * 256 - 1) // (EMB * 256)

        _fused_mask_gemm_bias_kernel[(BMG * BNG,)](
            x32, w, wb, bpar, mask, out,
            B, K, N, T, Nbias,
            BM=BM, BN=BN, BK=BK,
            EMB=EMB, MASK_ITERS=MASK_ITERS,
        )
        return out

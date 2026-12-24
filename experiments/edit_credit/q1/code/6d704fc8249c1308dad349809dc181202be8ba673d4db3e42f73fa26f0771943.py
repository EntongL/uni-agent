import torch
import triton
import triton.language as tl


@triton.jit
def _build_kernel(
    X_ptr, T_ptr, P_ptr, O_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
    DBG: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m0 = pid_m * BM
    n0 = pid_n * BN

    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    xptr = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(xptr, mask=mask2d, other=0.0)
    t = tl.trans(x)
    tc = tl.cumsum(t, axis=1)
    tptr = T_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(tptr, tc, mask=mask2d.T)

    if DBG:
        if pid_m == 0 and pid_n == 0:
            tl.store(T_ptr + 0, tc[0, 0])          # [0]  out[0,0]
            tl.store(T_ptr + 1, x[0, 0])           # [1]  x[0,0]
            tl.store(T_ptr + 2, x[1, 0])           # [2]  x[1,0]
            tl.store(T_ptr + 3, x[0, 1])           # [3]  x[0,1]
            tl.store(T_ptr + 4, x[1, 1])           # [4]  x[1,1]
            tl.store(T_ptr + 5, tl.max(x, 0))      # [5]  max over m
            tl.store(T_ptr + 6, tl.max(x, 1))      # [6]  max over n
            tl.store(T_ptr + 7, tl.sum(x, 0))      # [7]  sum over m
            tl.store(T_ptr + 8, tl.sum(x, 1))      # [8]  sum over n
            tl.store(T_ptr + 9, x[0, 15])          # [9]  x[0,15]
            tl.store(T_ptr + 10, x[15, 0])         # [10] x[15,0]


@triton.jit
def _copy_kernel(
    T_ptr, O_ptr,
    N, M,
    BLOCK: tl.constexpr,
    DBG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * M
    mask = offs < total
    val = tl.load(T_ptr + offs, mask=mask)
    tl.store(O_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        # ---------------- DIAGNOSTIC (transient): report kernel vs torch GT ----
        if (self.dim1 == 0 and self.dim2 == 1 and x.dim() == 2):
            M = x.shape[0]
            N = x.shape[1]
            GT = torch.cumsum(torch.transpose(x, 0, 1), dim=1).contiguous()
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            T = torch.empty((N, M), device=x.device, dtype=x.dtype)
            P = torch.zeros((16,), device=x.device, dtype=x.dtype)
            BM = min(32, triton.next_power_of_2(max(1, M)))
            BN = min(32, triton.next_power_of_2(max(1, N)))
            _build_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, T, P, out, M, N, BM=BM, BN=BN, DBG=True)
            BLOCK = 1024
            _copy_kernel[(triton.cdiv(N * M, BLOCK),)](T, out, N, M, BLOCK=BLOCK, DBG=True)
            # P: [0]=out[0,0] [1]=x00 [2]=x10 [3]=x01 [4]=x11 [5]=max_m [6]=max_n
            #     [7]=sum_m [8]=sum_n [9]=x015 [10]=x150  (11..15 zero)
            # GT : (N, M) exact torch reference (transpose then cumsum dim1)
            return [P, GT, out]
        # ----------------------------- normal path ----------------------------
        y = torch.transpose(x, self.dim1, self.dim2)
        y = torch.cumsum(y, dim=self.dim2)
        return y

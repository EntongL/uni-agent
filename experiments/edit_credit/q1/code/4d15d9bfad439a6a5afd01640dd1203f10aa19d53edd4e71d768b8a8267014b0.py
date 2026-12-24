import torch
import torch.nn as nn
import triton
import triton.language as tl

# Module-level shape constants mirrored from the reference (informational;
# forward derives all sizes from x and the parameters at call time).
INPUT_SIZE_DEFAULT = 64
BIAS_SHAPE_DEFAULT = (INPUT_SIZE_DEFAULT,)


@triton.jit
def _siglinear_kernel(
    Xp,      # input activations [M, K], K contiguous
    Wp,      # weight [N, K], K contiguous  (row n = out n, col k = in k)
    LBp,     # linear bias [N]
    Outp,    # intermediate y = (sigmoid(x) @ W^T + lb) [M, N], N contiguous
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=Xp.dtype.element_ty)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        mask_k = kk < K
        mask_x = (rm[:, None] < M) & (mask_k[None, :])
        mask_w = (rn[:, None] < N) & (mask_k[None, :])
        xv = tl.load(Xp + rm[:, None] * K + kk[None, :], mask=mask_x, other=0.0)
        xsg = tl.sigmoid(xv)                          # [BM, BK]
        wv = tl.load(Wp + rn[:, None] * K + kk[None, :], mask=mask_w, other=0.0)  # [BN, BK]
        acc += tl.dot(xsg, tl.trans(wv))              # [BM, BN]

    lb = tl.load(LBp + rn, mask=rn < N, other=0.0)
    acc += lb[None, :]

    optr = Outp + rm[:, None] * N + rn[None, :]
    tl.store(optr, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def _addbias_kernel(
    Yp,   # intermediate [M, N], N contiguous
    BP,   # bias [N]
    Op,   # out [M, N]
    M, N,
    BLK: tl.constexpr,
):
    flat = tl.program_id(0) * BLK + tl.arange(0, BLK)
    m = flat // N
    n = flat % N
    msk = (m < M) & (n < N)
    yv = tl.load(Yp + flat, mask=msk, other=0.0)
    bv = tl.load(BP + n, mask=n < N, other=0.0)
    tl.store(Op + flat, yv + bv, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, input_size=None, bias_shape=None):
        super().__init__()
        if input_size is None:
            input_size = INPUT_SIZE_DEFAULT
        if bias_shape is None:
            bias_shape = BIAS_SHAPE_DEFAULT
        if not torch.is_tensor(bias_shape):
            try:
                bs = tuple(int(v) for v in bias_shape)
            except Exception:
                bs = (int(input_size),)
        self.in_size = int(input_size)
        self.bias_shape = bs
        self.weight = nn.Parameter(torch.empty(self.in_size, self.in_size))
        self.bias = nn.Parameter(torch.empty(bs))
        self._inited = False

    def _ensure_state(self, x, device, dtype):
        if not self._inited:
            with torch.no_grad():
                self.weight = nn.Parameter(
                    torch.randn(self.in_size, self.in_size, device=device, dtype=dtype))
                self.bias = nn.Parameter(
                    torch.randn(self.bias_shape, device=device, dtype=dtype))
            self._inited = True

    def forward(self, x):
        x2 = x.contiguous()
        M, K = x2.shape
        N = K
        self._ensure_state(x2, x2.device, x2.dtype)
        Wc = self.weight.contiguous()
        LB = self.bias.contiguous()

        BM = 64 if M > 64 else max(16, triton.next_power_of_2(M))
        BN = 64
        BK = 64
        y = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        _siglinear_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2, Wc, LB, y, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        out = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        BLK = 256
        _addbias_kernel[(triton.cdiv(M * N, BLK),)](y, LB, out, M, N, BLK=BLK)
        return out


# Mirror reference module-level names.
input_size = INPUT_SIZE_DEFAULT
bias_shape = BIAS_SHAPE_DEFAULT


def get_inputs():
    return [torch.randn(16, input_size)]


def get_init_inputs():
    return [input_size, bias_shape]

import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, OUT,
                           N, K, C, H, W, SS, K2,
                           S0, S1, S2, S3, S4, S5,
                           NH, NS,
                           BM: tl.constexpr, BN: tl.constexpr,
                           BH: tl.constexpr, BW: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    hb = tl.program_id(2)

    hh = hb * BH + tl.arange(0, BH)
    ww = tl.arange(0, BW)

    for j in tl.range(0, BM * BN):
        mm = j // BN
        nn = j % BN
        m = pid_m * BM + mm
        n = pid_n * BN + nn
        # source flat over (N, K, C, H, W);  this tile holds k=n, c=0
        base = (m * K + n) * C * (H * W) + hh * W + ww
        cv = tl.ceil(tl.load(X + base))
        kk = n // SS
        ss_ = n - kk * SS
        # dest flat offset: out (K2, N, H, W, C', SS), c'=0
        doff = (kk * S0 + m * S1 + hh * S2 + ww * S3 + 0 * S4 + ss_ * S5)
        doff = doff + tl.zeros((BH, BW), tl.int32) * (NH + NS)
        tl.store(OUT + doff, cv)


def _ceil_split_cat(x, ss, nc):
    x = x.contiguous()
    N, K, C, H, W = x.shape
    SS = int(ss)
    NC = int(nc)
    K2 = K // SS

    # Layout (verified by reshape/permute/cat on torch, not hand-assumed):
    #   base = x.reshape(N, K2, SS, H, W, C)          (N,K2,SS,H,W,C)
    #   base.permute(1,0,3,4,5,2)  ->  (K2,N,H,W,C,SS)
    #   torch.cat([...], dim=NC)  ->  (K2,N,H,W,C',SS),  C' = C*4
    # NC is a dim index into the permuted tensor, so NC is 0..5.  The NC-th
    # position is consumed by the cat dim (carries the 4x channels); the NC-th
    # permuted stride is multiplied by C (==1 here).  All other permuted dims
    # keep their permuted strides.
    #   permuted strides (K2,N,H,W,C,SS) = (N*H*W*C*SS, H*W*C*SS, W*C*SS, C*SS, SS, 1)
    #   cat stride for NC = S_NC * C
    S0 = N * H * W * C * SS
    S1 = H * W * C * SS
    S2 = W * C * SS
    S3 = C * SS
    S4 = SS
    S5 = 1
    perm = [S0, S1, S2, S3, S4, S5]
    for d in range(6):
        if d == NC:
            perm[d] = perm[d] * C
    S0, S1, S2, S3, S4, S5 = perm

    # OUT shape = permuted shape with the NC-th axis scaled by C (the cat).
    pshape = [K2, N, H, W, C, SS]
    pshape[NC] = pshape[NC] * C
    out_shape = tuple(pshape)

    BW = min(triton.next_power_of_2(W), 64)
    BH = max(1, min(128 // BW, H))
    if H % BH != 0:
        BH = 1
    BM, BN = 16, 16

    out = x.new_empty(out_shape)
    grid = (triton.cdiv(N, BM), triton.cdiv(K, BN), triton.cdiv(H, BH))
    _ceil_split_cat_kernel[grid](x, out, N, K, C, H, W, SS, K2,
                                 S0, S1, S2, S3, S4, S5,
                                 NH=H, NS=SS,
                                 BM=BM, BN=BN, BH=BH, BW=BW)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        return _ceil_split_cat(x, self.split_size_or_sections, self.num_channels)

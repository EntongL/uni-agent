import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_kernel(X, OUT,
                           N, K, C, H, W, SS, NC,
                           K2, O0, O1, O2, O3, O4,
                           BM, BN, BLK,
                           BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                           EVEN_H: tl.constexpr, EVEN_W: tl.constexpr,
                           FIVE_D: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # ---- source coords (canonical 5D: [N, K, C, H, W]) ----
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    hh = tl.arange(0, BLOCK_H)
    ww = tl.arange(0, BLOCK_W)

    # 4D source: n = k*CC + c ; 5D source: m=n, n=c, k=0
    if FIVE_D:
        src_m = m
        src_c = n
        src_k = 0
        src_off = ((src_m * K + src_k) * C + src_c) * (H * W)
    else:
        src_k = n // C
        src_c = n - src_k * C
        src_m = m
        src_off = ((src_m * K + src_k) * C + src_c) * (H * W)

    for hb in tl.range(0, H, BLOCK_H):
        for wb in tl.range(0, W, BLOCK_W):
            h = hb + hh
            w = wb + ww
            base = src_off + (h * W + w)
            xv = tl.load(X + base)
            cv = tl.ceil(xv)

            # ---- destination coords (canonical 5D: [K2, N, H, W, C]) ----
            if FIVE_D:
                dst_k = n // SS          # chunk index
                dst_c = n - dst_k * SS   # intra-chunk
                # dst5 = [dst_k, src_m, h, w, dst_c]
                if EVEN_H and EVEN_W:
                    d0 = dst_k * (N * H * W * C)
                    d1 = src_m * (H * W * C)
                    d2 = h * (W * C)
                    d3 = w * C
                    doff = d0 + d1 + d2 + d3 + dst_c
                else:
                    doff = (((((dst_k * N + src_m) * H + h) * W + w) * C) + dst_c)
            else:
                dst_k = src_k // SS
                dst_c = src_c
                # dst5 = [dst_k, src_m, h, w, dst_c]
                if EVEN_H and EVEN_W:
                    d0 = dst_k * (N * H * W * C)
                    d1 = src_m * (H * W * C)
                    d2 = h * (W * C)
                    d3 = w * C
                    doff = d0 + d1 + d2 + d3 + dst_c
                else:
                    doff = (((((dst_k * N + src_m) * H + h) * W + w) * C) + dst_c)

            tl.store(OUT + doff, cv)


def _ceil_split_cat(x, ss, nc):
    x = x.contiguous()
    K, C, H, W = x.shape[1], x.shape[2], x.shape[3], x.shape[4]
    N = x.shape[0]
    SS = int(ss)
    NC = int(nc)
    K2 = K // SS

    BM, BN = 16, 16
    BW = min(triton.next_power_of_2(W), 64)
    BH = max(1, 128 // BW)
    if BH > H:
        BH = H
    if H % BH != 0:
        BH = 1
    BLOCK_H = BH
    BLOCK_W = BW

    if K2 == 1:
        out = x.new_empty((N, C, H, W))
        grid = (triton.cdiv(N, BM), triton.cdiv(C, BN))
        _ceil_split_cat_kernel[grid](x, out, N, K, C, H, W, SS, NC,
                                     K2, 0, 0, 0, 0, 0,
                                     BM, BN, 1,
                                     BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                                     EVEN_H=(H % BH == 0), EVEN_W=(W % BW == 0),
                                     FIVE_D=False)
        return out

    out = x.new_empty((K2, N, H, W, C))
    grid = (triton.cdiv(N, BM), triton.cdiv(C, BN))
    _ceil_split_cat_kernel[grid](x, out, N, K, C, H, W, SS, NC,
                                 K2, 0, 0, 0, 0, 0,
                                 BM, BN, 1,
                                 BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                                 EVEN_H=(H % BH == 0), EVEN_W=(W % BW == 0),
                                 FIVE_D=True)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        return _ceil_split_cat(x, self.split_size_or_sections, self.num_channels)

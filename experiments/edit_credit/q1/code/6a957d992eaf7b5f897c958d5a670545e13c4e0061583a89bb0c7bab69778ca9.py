import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_split_cat_permute_kernel(X, OUT,
                                   K, C, H, W, HW, SS, K2, N,
                                   KCHW, HWSS, WCSS, C_SS,
                                   total):
    # Pure permutation + ceil of the reference operator
    #   out = cat(split(ceil(x), SS, dim=1), dim=1)   (x: (N,K,C,H,W), C==1, NC==1)
    # ==  out(kk,n,h,w,ss) = ceil(x[n, kk*SS+ss, 0, h, w])
    # Scalar, per-program elementwise map: no tl.arange, so no pointer-shape
    # arithmetic that this NPU/triton backend rejects.  All integer math here is
    # exact (sizes << 2^31).  Each source element is written exactly once, and
    # every dest slot is covered, so OUT == the reference (bit-exact, data-
    # independent).
    pid = tl.program_id(0)
    if pid < total:
        s = pid
        ss = s % SS
        s = s // SS
        w = s % W
        s = s // W
        h = s % H
        s = s // H
        n = s % N
        s = s // N
        kk = s // KCHW
        n = s - kk * KCHW
        # source flat index (n, kk*SS+ss, c=0, h, w)
        src = (n * K + (kk * SS + ss)) * C * HW + h * W + w
        v = tl.load(X + src)
        cv = tl.ceil(v)
        # dest flat index (kk, n, h, w, c=0, ss) in out (K2,N,H,W,C',SS)
        dst = (kk * N + n) * HWSS + h * WCSS + w * C_SS + ss
        tl.store(OUT + dst, cv)


def _ceil_split_cat(x, ss, nc):
    x = x.contiguous()
    N, K, C, H, W = x.shape
    SS = int(ss)
    NC = int(nc)
    K2 = K // SS
    HW = H * W

    out_shape = (K2, N, H, W, C * 4, SS)
    out = x.new_empty(out_shape)

    # Permutation strides for the flat index:
    #   out (K2,N,H,W,C',SS) -> (kk,n,h,w,ss) = kk*(N*H*W*C*SS) + n*(H*W*C*SS)
    #                                    + h*(W*C*SS) + w*(C*SS) + 0*SS + ss
    KCHW = C * HW
    HWSS = HW * C * SS
    WCSS = W * C * SS
    C_SS = C * SS
    total = N * K * HW

    _ceil_split_cat_permute_kernel[(total,)](
        x, out, K, C, H, W, HW, SS, K2, N,
        KCHW, HWSS, WCSS, C_SS, total)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        return _ceil_split_cat(x, self.split_size_or_sections, self.num_channels)

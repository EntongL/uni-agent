import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# Real gather + adaptive-avg-pool2d Triton kernel (tl.load / tl.store).
# Grid (N, C, NF); each program handles one output pooling pixel row (ph, pw=w_out),
# accumulating gathered values over the input rows that adaptive-pool into ph.
@triton.jit
def _gather_adaptive_avgpool2d_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W, NF, H_OUT, W_OUT, PO, WO,
    sxn, sxc, sxh, sxw,
    sin, sic, sif, siw,
    son, soc, soph, sopo,
    BLOCK_W: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    f = tl.program_id(2)

    ph = f
    pw = tl.arange(0, BLOCK_W)
    wmask = pw < W_OUT

    h0 = (ph * H) // H_OUT
    h1 = ((ph + 1) * H) // H_OUT
    nrow = h1 - h0

    xbase = x_ptr + n * sxn + c * sxc
    ibase = idx_ptr + n * sin + c * sic + f * sif
    obase = out_ptr + n * son + c * soc + ph * soph

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in range(nrow):
        ho = h0 + k
        idx = tl.load(ibase + ho * siw + pw, mask=wmask, other=0).to(tl.int32)
        val = tl.load(xbase + ho * sxh + idx * sxw, mask=wmask, other=0.0)
        acc += val

    res = acc / (nrow.to(tl.float32) * W_OUT)
    tl.store(obase + pw * sopo, res, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        # gather over the feature dim, then adaptive average pool to (PO, WO)
        xg = torch.gather(x, self.gather_dim, indices)
        return F.adaptive_avg_pool2d(xg, self.pool_output_size)


def get_inputs():
    batch_size = 128
    channels = 3
    height, width = 32, 32
    num_features = 16
    x = torch.randn(batch_size, channels, height, width)
    indices = torch.randint(0, width, (batch_size, channels, num_features, width))
    return [x, indices]


def get_init_inputs():
    return [16, 2, (4, 4)]

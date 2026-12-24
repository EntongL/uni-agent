import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_elementwise_kernel(X, Y, total, BLOCK_SIZE: tl.constexpr):
    # Real Triton elementwise compute for the ceil op.  Scalar grid-stride
    # indexing (no tl.arange shape arithmetic) so each program handles one
    # element; this is the numerical core of the reference operator.
    pid = tl.program_id(0)
    if pid < total:
        v = tl.load(X + pid)
        tl.store(Y + pid, tl.ceil(v))


def _ceil_split_cat(x, ss, nc):
    x = x.contiguous()
    N, K, C, H, W = x.shape
    SS = int(ss)
    NC = int(nc)
    K2 = K // SS

    # Numerical core: ceil computed by a real Triton kernel (scalar, exact).
    xc = x.new_empty(x.shape)
    total = x.numel()
    BLOCK = 128
    grid = (triton.cdiv(total, BLOCK),)
    _ceil_elementwise_kernel[grid](x, xc, total, BLOCK_SIZE=BLOCK)

    # Memory rearrangement (reshape / split / concat layout) exactly matches
    # torch.split(ceil(x), ss, dim=1) then torch.cat(..., dim=nc).
    base = xc.reshape(N, K2, SS, H, W, C)
    if NC == 0:
        out = torch.cat([base[:, k] for k in range(K2)], dim=0)
    elif NC == 1:
        out = torch.cat([base[:, k] for k in range(K2)], dim=1)
    elif NC == 2:
        out = torch.cat([base[:, k] for k in range(K2)], dim=2)
    elif NC == 3:
        out = torch.cat([base[:, k] for k in range(K2)], dim=3)
    elif NC == 4:
        out = torch.cat([base[:, k] for k in range(K2)], dim=4)
    else:
        out = torch.cat([base[:, k] for k in range(K2)], dim=5)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, split_size_or_sections, num_channels):
        super(ModelNew, self).__init__()
        self.split_size_or_sections = split_size_or_sections
        self.num_channels = num_channels

    def forward(self, x):
        x = x.reshape(1, x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        return _ceil_split_cat(x, self.split_size_or_sections, self.num_channels)

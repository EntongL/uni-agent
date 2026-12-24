import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.p = nn.PReLU(num_parameters)

    def forward(self, x):
        w = self.p.weight
        tanh_x = torch.tanh(x)
        ref = F.prelu(tanh_x, w)
        x = x.reshape(-1)
        wv = w.reshape(-1)
        rf = ref.reshape(-1)
        tx = tanh_x.reshape(-1)
        neg = (x < 0).sum().item()
        pos = (x >= 0).sum().item()
        i = 14
        j = 10
        info = (f"[PROBE] xdt={x.dtype} nd={x.dim()} neg={neg} pos={pos} "
                f"x14={x[i].item():.6g} tx14={tx[i].item():.6g} "
                f"ref14={rf[i].item():.6g} | x10={x[j].item():.6g} "
                f"tx10={tx[j].item():.6g} ref10={rf[j].item():.6g} | "
                f"negfrac={(x<0).float().mean().item():.6f} "
                f"negfrac_tx={(tx<0).float().mean().item():.6f} | "
                f"w={wv.tolist()} x02={x[0:2].tolist()} w02={wv[0:2].tolist()} "
                f"ref02={rf[0:2].tolist()} tx02={tx[0:2].tolist()}")
        print(info)
        return ref

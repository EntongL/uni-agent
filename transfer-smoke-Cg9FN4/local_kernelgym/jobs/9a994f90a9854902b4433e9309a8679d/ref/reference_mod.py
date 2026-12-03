import torch


class Model(torch.nn.Module):
    def forward(self, x):
        f = x.float()
        return (f - f.mean(dim=-1, keepdim=True)).half()


def get_inputs():
    return [torch.randn(32, 4096, dtype=torch.float16)]


def get_init_inputs():
    return []

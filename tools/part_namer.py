"""A small model on top of our detector's inner layers that only names a cut-out part (P-68)."""
import numpy as np
import torch

from ada.pointer import small_net

N = 16


def fit(x, y, decay=0.05, steps=400, balance=0.5, seeds=3):
    """Softmax with one hidden layer, trained in seconds. Rare kinds count more (share to the power -balance)."""
    mean, std = x.mean(0), x.std(0) + 1e-3
    X, Y = torch.from_numpy((x - mean) / std), torch.from_numpy(y).long()
    n = torch.bincount(Y, minlength=N).float()
    w = torch.where(n > 0, (n.clamp(min=1) / n.sum()) ** -balance, torch.zeros(N))
    w = w / (w[Y].mean())
    nets = []
    for s in range(seeds):
        torch.manual_seed(s)
        net = small_net(X.shape[1], N)
        opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=decay)
        for i in range(steps):
            j = torch.randint(len(Y), (256,))
            loss = torch.nn.functional.cross_entropy(net(X[j]), Y[j], w, label_smoothing=0.05)
            opt.zero_grad(), loss.backward(), opt.step()
            opt.param_groups[0]["lr"] = 2e-3 * (1 - i / steps)
        nets.append(net.eval())
    return {"mean": mean, "std": std, "nets": nets}


def name(m, x):
    X = torch.from_numpy(((x - m["mean"]) / m["std"]).astype(np.float32))
    with torch.no_grad():
        return sum(n(X).softmax(1) for n in m["nets"]).numpy() / len(m["nets"])

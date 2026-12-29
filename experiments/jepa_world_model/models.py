"""Models and losses for 123_jepa_world_model.

MLP encoder / action-conditioned residual predictor / decoder (Recon-WM only).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ACTIONS = 4


class Encoder(nn.Module):
    def __init__(self, obs_dim, hidden=128, d=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    """Action-conditioned predictor with residual update: z_hat_{t+1} = z_t + g(z_t, a_t)."""

    def __init__(self, d, hidden=128, n_actions=N_ACTIONS):
        super().__init__()
        self.n_actions = n_actions
        self.residual = True
        self.fc1 = nn.Linear(d + n_actions, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d)
        # small residual at init for stable early training
        nn.init.zeros_(self.fc3.bias)
        with torch.no_grad():
            self.fc3.weight.mul_(0.1)

    def forward(self, z, action_onehot):
        h = torch.cat([z, action_onehot], dim=-1)
        h = F.gelu(self.fc1(h))
        h = F.gelu(self.fc2(h))
        return z + self.fc3(h)


class Decoder(nn.Module):
    def __init__(self, obs_dim, hidden=128, d=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, obs_dim),
        )

    def forward(self, z):
        # returns raw logits; train.py applies sigmoid for MSE or BCE-with-logits
        return self.net(z)


class WorldModel(nn.Module):
    """Container for JEPA-WM (encoder + EMA target encoder + predictor) or
    Recon-WM (encoder + predictor + decoder, no EMA target)."""

    def __init__(self, obs_dim, model_type="jepa", d=64, hidden=128):
        super().__init__()
        assert model_type in ("jepa", "recon")
        self.obs_dim = obs_dim
        self.model_type = model_type
        self.d = d
        self.encoder = Encoder(obs_dim, hidden=hidden, d=d)
        self.predictor = Predictor(d, hidden=hidden)
        if model_type == "jepa":
            self.target_encoder = copy.deepcopy(self.encoder)
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)
            self.decoder = None
        else:
            self.target_encoder = None
            self.decoder = Decoder(obs_dim, hidden=hidden, d=d)

    @torch.no_grad()
    def ema_update(self, beta):
        for po, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(beta).add_(po.data, alpha=1.0 - beta)

    def encode_online(self, obs):
        return self.encoder(obs)

    def encode_target(self, obs):
        if self.target_encoder is not None:
            with torch.no_grad():
                return self.target_encoder(obs)
        return self.encoder(obs)

    def predict(self, z, action_onehot):
        return self.predictor(z, action_onehot)


# ----------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------

def norm_mse(p, t, eps=1e-8):
    """Scale-invariant MSE: ||p - t||^2 / (||p||^2 + ||t||^2 + eps), per sample, averaged."""
    num = ((p - t) ** 2).sum(dim=-1)
    den = (p ** 2).sum(dim=-1) + (t ** 2).sum(dim=-1) + eps
    return (num / den).mean()


def cosine_loss(p, t, eps=1e-8):
    return (1.0 - F.cosine_similarity(p, t, dim=-1, eps=eps)).mean()


def vicreg_var(z, gamma=1.0, eps=1e-4):
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(gamma - std).mean()


def vicreg_cov(z):
    n = z.shape[0]
    zc = z - z.mean(dim=0)
    cov = (zc.T @ zc) / max(n - 1, 1)
    d = cov.shape[0]
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d


def action_onehot(actions, n_actions=N_ACTIONS):
    return F.one_hot(actions.long(), num_classes=n_actions).float()

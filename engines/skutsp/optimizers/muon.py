# Muon kernels: Copyright (c) 2024 Keller Jordan. See LICENSE.muon.
from collections import defaultdict

import torch


def zeropower_via_newtonschulz5(G, steps):
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update


class BatchedMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.0005, weight_decay=0, momentum=0.95):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            batches = defaultdict(list)
            for p in group['params']:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if not self.state[p]:
                    self.state[p]['momentum_buffer'] = torch.zeros_like(p)
                batches[(p.shape, p.dtype, p.device)].append(p)
            for params in batches.values():
                grads = torch.stack([p.grad for p in params])
                momentum = torch.stack([self.state[p]['momentum_buffer'] for p in params])
                updates = muon_update(grads, momentum, beta=group['momentum'])
                for i, p in enumerate(params):
                    self.state[p]['momentum_buffer'].copy_(momentum[i])
                    p.grad.copy_(grads[i])
                    p.mul_(1 - group['lr'] * group['weight_decay'])
                    p.add_(updates[i], alpha=-group['lr'])
        return loss


class Muon:
    def __init__(self, model, args):
        hidden = []
        auxiliary = []
        report = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            use_muon = (param.ndim == 2 and name.endswith('.weight')
                        and not name.startswith('enc_value_embedding.')
                        and '.linear_pred.' not in name)
            (hidden if use_muon else auxiliary).append(param)
            report.append({'name': name, 'shape': list(param.shape), 'numel': param.numel(),
                           'optimizer': 'Muon' if use_muon else 'AdamW'})
        assert hidden and auxiliary
        ids = [id(p) for p in hidden + auxiliary]
        assert len(ids) == len(set(ids)) == len([p for p in model.parameters() if p.requires_grad])
        self.muon = BatchedMuon(hidden, lr=args.muon_lr, weight_decay=args.weight_decay,
                               momentum=args.muon_momentum)
        self.adamw = torch.optim.AdamW(auxiliary, lr=args.learning_rate,
                                      weight_decay=args.weight_decay)
        self.param_groups = self.muon.param_groups + self.adamw.param_groups
        for group in self.param_groups:
            group['initial_lr'] = group['lr']
        self.description = {
            'implementation': 'official muon_update, batched by weight shape',
            'muon_lr': args.muon_lr, 'adamw_lr': args.learning_rate,
            'muon_momentum': args.muon_momentum, 'muon_ns_steps': 5,
            'muon_nesterov': True, 'weight_decay': args.weight_decay,
            'adamw_betas': [0.9, 0.999], 'adamw_eps': 1e-8,
            'muon_parameter_count': sum(p.numel() for p in hidden),
            'adamw_parameter_count': sum(p.numel() for p in auxiliary),
            'parameters': report,
        }

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return {'muon': self.muon.state_dict(), 'adamw': self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state['muon'])
        self.adamw.load_state_dict(state['adamw'])
        self.param_groups = self.muon.param_groups + self.adamw.param_groups

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Modified from https://github.com/facebookresearch/PoseDiffusion/blob/main/pose_diffusion/models/gaussian_diffuser.py and thanks to the open-sourced code of diffloc : https://github.com/liw95/DiffLoc

# x: [B,T,D], z: [B,T,C]; typical poses use D=6, with translation in the first three coordinates.
# B bs、T frames、C feature dim；d = 6

import math
from collections import namedtuple

import torch
from torch import nn, einsum
import torch.nn.functional as F
import numpy as np
from einops import rearrange, reduce
from utils.utils import calc_vos_simple
from torchdiffeq import odeint
from torch.func import jacrev, vmap, vjp

ModelPrediction_flow = namedtuple("ModelPrediction", ["pred_v"])


# helpers functions

def expand_t_like_x(t, x):
    """Match the time tensor to the state device, dtype, and broadcast rank.
    """
    t = t.to(device=x.device, dtype=x.dtype)
    while t.dim() < x.dim():
        t = t.unsqueeze(-1)
    return t

# loss class

class AtLocCriterion(nn.Module):
    def __init__(self, loss_fn=nn.L1Loss()):
        super(AtLocCriterion, self).__init__()
        self.loss_fn = loss_fn

    def forward(self, pred, targ):
        s = pred.size()
        loss = self.loss_fn(pred.view(-1, *s[2:]), targ.view(-1, *s[2:]))
        return loss


class AtLocPlusCriterion(nn.Module):
    def __init__(self, loss_fn=nn.L1Loss()):
        super(AtLocPlusCriterion, self).__init__()
        self.loss_fn = loss_fn

    def forward(self, pred, targ):
        # absolute pose loss
        s = pred.size()
        abs_loss = self.loss_fn(pred.view(-1, *s[2:]), targ.view(-1, *s[2:]))
        # get the VOs
        pred_vos = calc_vos_simple(pred)
        targ_vos = calc_vos_simple(targ)

        # VO loss
        s = pred_vos.size()
        vo_loss = self.loss_fn(pred_vos.view(-1, *s[2:]), targ_vos.view(-1, *s[2:]))

        # total loss
        loss = abs_loss + vo_loss

        return loss
    
class GaussianFlowMatching(nn.Module):
    """
    Implement conditional straight-path flow matching on Euclidean pose coordinates.
    """
    def __init__(
        self,
        sampling_timesteps=None,
        loss_type="AtLocPlus"
    ):
        #Configure the velocity model and its legacy-compatible loss settings.
        super().__init__()

        self.sampling_timesteps = sampling_timesteps
        self.loss_type = loss_type

        self.init_diff_hyper(self.loss_type)

    def init_diff_hyper(
        self,
        loss_type):
        
        self.loss_type = loss_type

        self.loss_type = loss_type
        if self.loss_type == 'l1':
            self.loss_fn = nn.L1Loss()
        elif self.loss_type == 'AtLoc':
            self.loss_fn = AtLocCriterion()
        else:
            self.loss_fn = AtLocPlusCriterion()

    def flow_model_predictions(self, x, t, z):
        """
        Wrap the network output as a predicted flow velocity.
        """
        pred_v = self.model(x, t, z)
        return ModelPrediction_flow(pred_v)

    def flow_sample(self, shape, z, sampling_timesteps=20):
        """
        Euler-integrate Gaussian noise at t=0 toward data at t=1.
        """
        device = next(self.parameters()).device
        x_1 = torch.randn(shape, device=device) # x noise
        t0, t1 = 0.0, 1.0
        dt = (t1 - t0) / sampling_timesteps
        x = x_1.clone()
        t = torch.zeros(x_1.size(0), 1).to(device)
        t_expanded = expand_t_like_x(t, x_1)
        xs = []
        xs.append(x_1)

        for _ in range(sampling_timesteps):
            v = self.flow_model_predictions(x, t, z).pred_v
            x = x + dt * v
            t = t + dt
            xs.append(x)
        return x, xs # res and traj

    def flow_sample_mc_dropout(self, z,x_1, sampling_timesteps=20):
        """
        Integrate supplied initial noise without changing the model dropout mode. noise is taken from outside so that it controls random seed
        """
        device = next(self.parameters()).device
        t0, t1 = 0.0, 1.0
        dt = (t1 - t0) / sampling_timesteps
        x = x_1.clone()

        t = torch.zeros(x_1.size(0), 1).to(device)
        t_expanded = expand_t_like_x(t, x_1)
        for _ in range(sampling_timesteps):
            v = self.flow_model_predictions(x, t, z).pred_v
            x = x + dt * v
            t = t + dt

        return x, x

    def flow_sample_one_step(self, shape, z):
        """
        Estimate the data endpoint from one velocity prediction at t=0 ( noise ).
        """

        device = z.device
        x_1 = torch.randn(shape, device=device)

        t = torch.zeros(x_1.size(0), 1)
        t_expanded = expand_t_like_x(t, x_1)
        v = self.flow_model_predictions(x_1, t_expanded, z).pred_v
        x = self.predict_pose_from_v(x_1,t,v)
        return x,x

    def predict_pose_from_v(self,x_t, t, v_t):
        """
        Extrapolate the data endpoint under the straight-line velocity target.
        """

        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x_t.device, dtype=x_t.dtype)
        t = t.to(device=x_t.device, dtype=x_t.dtype)
        while t.dim() < x_t.dim():
            t = t.unsqueeze(-1)

        # From x(t)=t*x_0+(1-t)*x_1 and v=x_0-x_1; this is endpoint extrapolation, not an exact nonlinear ODE solution.
        x0_hat = x_t + (1.0 - t) * v_t

        return x0_hat

    def p_losses(
        self,
        x_0,
        t,
        z=None,
        noise=None,
    ):
        """
        Interpolate noise and data, then regress the data-minus-noise velocity.
        """
        x_1 = torch.randn_like(x_0) # x_0 = x_data x_1 = x_noise
        t = expand_t_like_x(t, x_0) # expand t
        x_t = t * x_0 + (1.0 - t) * x_1 # interpolate
        model_out = self.model(x_t, t, z) # get v_pred
        target_v = x_0-x_1 # get v_gt

        x_0_pred = self.predict_pose_from_v(x_t,t,model_out) # predict x_0 from v_pred
        loss = self.loss_fn(model_out, target_v)

        return {
            "flowloss": loss,
            "noise": noise,
            "x_0_pred": x_0_pred,
            "x_t": x_t,
            "t": t,
            "pred_v": model_out,
        }

    def forward(self, pose, z=None, *args, **kwargs):
        b = len(pose)
        t = torch.rand(b, device=pose.device)
        return self.p_losses(pose, t, z=z, *args, **kwargs)

    # Divergence calculation functions
    def div_fn_fixed(self):
        """
        Build an exact per-frame Jacobian-block trace calculator
        Jacabian shape: [3, 6, 3, 6]。
        diag_{ij} = ∂v_{ij} / ∂x_{ij}。
        sum to get jacabian : one per frame。
        """

        def u_single_sample(x_s, t_s, z_s):
            """
            Evaluate the conditional velocity field for one sequence.
            """
            x_batched = x_s.unsqueeze(0) 
            t_batched = t_s.unsqueeze(0)
            z_batched = z_s.unsqueeze(0) 
            v_out = self.flow_model_predictions(x_batched, t_batched, z_batched).pred_v
            return v_out.squeeze(0) # [3, 6] 

        def divergence_single_sample(x_s, t_s, z_s):
            """
            Trace the self-Jacobian block of each frame over pose coordinates.
            """
            # The Jacobian has shape [T,D,T,D]; frame traces sum to the full sequence divergence.
            jac = jacrev(u_single_sample, argnums=0)(x_s, t_s, z_s) 

            # Select derivatives with matching output/input frame and coordinate indices. diag_elements[i, j] = ∂v_{ij} / ∂x_{ij}
            diag_elements = torch.einsum('ijij->ij', jac) 
            frame_divergence = diag_elements.sum(dim=1)
            return frame_divergence

        def divergence_batched(x, t, z):
            """
            Vectorize exact block-trace evaluation across independent batch samples.
            """
            div_fn_batched = vmap(
                divergence_single_sample,
                in_dims=(0, 0, 0)
            )

            return div_fn_batched(x, t, z)

        return divergence_batched

    def output_and_div(self, x, t, z, req=False, eps=None):
        """
        Return velocity and exact or Hutchinson-estimated per-frame traces.
        """
        # Density evaluation requires a deterministic vector field; use eval mode.
        v = self.flow_model_predictions(x, t, z).pred_v

        if req is True: # precise outpuf
            div_calculator = self.div_fn_fixed()
            div = div_calculator(x, t, z)
        else: # Hutchinson random estimation
            #define func (x_ -> v(x_))
            vecfield_x = lambda x_: self.flow_model_predictions(x_, t, z).pred_v
            if eps is None:
                eps = torch.empty_like(v).bernoulli_(0.5).mul_(2).add_(-1)
            v_out, vjpfunc = vjp(vecfield_x, x)            # 3. VJP (v, J)
            # VJP computes J^T eps, not J eps; the Hutchinson trace identity still applies.
            vJ_eps = vjpfunc(eps)[0]
            product = vJ_eps * eps
            div = product.sum(dim=2)

        return v, div

    def div_fn_tblock_fixed(self):
        """
        Build an exact trace calculator restricted to translation coordinates.
        """

        def u_single_sample(x_s, t_s, z_s):
            """
            Evaluate the conditional velocity field for one sequence.
            """
            v_out = self.flow_model_predictions(
                x_s.unsqueeze(0), t_s.unsqueeze(0), z_s.unsqueeze(0)
            ).pred_v
            return v_out.squeeze(0)

        def divergence_t_single(x_s, t_s, z_s):
            """
            Sum translation-coordinate Jacobian diagonals for one sequence.
            """
            # The Jacobian has shape [T,D,T,D]; frame traces sum to the full sequence divergence.
            
            jac = jacrev(u_single_sample, argnums=0)(x_s, t_s, z_s)
            # Select derivatives with matching output/input frame and coordinate indices.
            diag_elements = torch.einsum('ijij->ij', jac)
            frame_divergence_t = diag_elements[:, :3].sum(dim=1)
            return frame_divergence_t

        def divergence_t_batched(x, t, z):
            """Vectorize translation-block trace evaluation across the batch.

            """
            div_fn_batched = vmap(divergence_t_single, in_dims=(0, 0, 0))
            return div_fn_batched(x, t, z)

        return divergence_t_batched

    def output_and_div_tblock(self, x, t, z, use_exact_div=False, eps_t=None):
        """
        Return the full velocity and translation-only trace estimates.
        """

        # Density evaluation requires a deterministic vector field; use eval mode.
        v = self.flow_model_predictions(x, t, z).pred_v

        if use_exact_div:
            div_calculator_t = self.div_fn_tblock_fixed()
            div_t = div_calculator_t(x, t, z)
        else:
            if eps_t is None:
                B = x.size(0)
                eps_t = torch.empty(B, 3, 3, device=x.device, dtype=v.dtype).bernoulli_(0.5).mul_(2).add_(-1) # here frames are fixed to 3, and may need to be generalized for different numbers of frames

            eps = torch.zeros_like(v)  # Zero rotation probes isolate the translation Jacobian block, not a translation marginal density.
            eps[:, :, :3] = eps_t

            vecfield_x = lambda x_: self.flow_model_predictions(x_, t, z).pred_v
            _, vjpfunc = vjp(vecfield_x, x)
            # VJP computes J^T eps, not J eps; the Hutchinson trace identity still applies.
            vJ_eps = vjpfunc(eps)[0]
            div_t = (vJ_eps[:, :, :3] * eps[:, :, :3]).sum(dim=2)

        return v, div_t

    def compute_likelihood(self, xdata, z, n_steps=20, use_exact_div=False, normalize_bits_per_dim=True):
        """
        Attempt reverse-time density evaluation using fixed-step Euler integration.

        \[
        \frac{d}{dt}\log p_t(x(t)\mid z)
        =
        -\operatorname{div}_x v_\theta(x(t),t,z)
        \]

        """


        B = xdata.size(0)
        device = xdata.device

        x = xdata.clone()
        f = torch.zeros(B, 3, device=device)
        t = torch.ones(B, 1, 1, device=device)

        dt = -1.0 / n_steps
        for _ in range(n_steps):
            v, div = self.output_and_div(x, t, z, req=use_exact_div)
            x = x + dt * (-v)
            f = f + dt * (-div)
            t = t + dt

        xnoise = x
        fint   = f
        logp0_frame = -0.5 * (xnoise**2).sum(dim=2) - 0.5 * 6 * torch.log(
            torch.tensor(2 * torch.pi, device=device)
        )
        logp_frame = logp0_frame - fint
        logp_final = logp_frame[:, -1]

        if normalize_bits_per_dim:
            D = 6
            # This is signed log-density bits/dim; negative log-likelihood needs an additional minus sign.
            logp_frame = logp_frame / (D * torch.log(torch.tensor(2.0)))
            logp_final = logp_final / (D * torch.log(torch.tensor(2.0)))

        return logp_frame, logp_final
    
    @torch.no_grad()
    def compute_nllt(self,
                        xdata,
                        z,
                        use_exact_div=False,
                        normalize_bits_per_dim=True,
                        rtol=1e-4,
                        atol=1e-5,
                        method='dopri5'):
        """
        Attempt a translation-block NLL score using adaptive ODE integration.
        """
        B = xdata.size(0)
        device = xdata.device
        dtype = xdata.dtype

        x0 = xdata.clone()
        f0 = torch.zeros(B, 3, device=device, dtype=dtype)
        # Keep one Rademacher probe fixed throughout the adaptive ODE solve; frame count is still hard-coded.
        eps_t_const = torch.empty(B, 3, 3, device=device, dtype=dtype).bernoulli_(0.5).mul_(2).add_(-1)

        def odefunc(t_scalar, state):
            """Evaluate state and trace derivatives for the adaptive ODE solver.

            """
            x, f_t = state
            t_batch = t_scalar.view(1, 1, 1).expand(B, 1, 1)
            v, div_t = self.output_and_div_tblock(x, t_batch, z, use_exact_div=use_exact_div, eps_t=eps_t_const)
            # REVIEW: odeint already integrates over [1,0]; negating velocity reverses the state dynamics twice.

            dxdt = -v
            dfdt = -div_t
            return (dxdt, dfdt)

        t_span = torch.tensor([1.0, 0.0], device=device, dtype=dtype)

        x_traj, f_traj = odeint(odefunc, (x0, f0), t_span, rtol=rtol, atol=atol, method=method)
        x_end, f_end = x_traj[-1], f_traj[-1]

        xnoise_t = x_end[:, :, :3]
        logp0_t_frame = -0.5 * (xnoise_t ** 2).sum(dim=2) - 0.5 * 3 * torch.log(
            torch.tensor(2 * torch.pi, device=device, dtype=dtype)
        )

        logp_t_frame = logp0_t_frame - f_end
        logp_t_final = logp_t_frame[:, -1]

        nll_t_frame = -logp_t_frame
        nll_t_final = -logp_t_final

        if normalize_bits_per_dim:
            D_t = 3
            denom = (D_t * torch.log(torch.tensor(2.0, device=device, dtype=dtype)))
            nll_t_frame = nll_t_frame / denom
            nll_t_final = nll_t_final / denom

        return nll_t_frame, nll_t_final

    @torch.no_grad()
    def compute_batch_localizability(
        self,
        z_batch,
        number_monte_carlo_samples=10,
        sampling_timesteps=4,
        normalize_bits_per_dim=True,
    ):
        """
        Attempt a Monte Carlo estimate of conditional localization concentration.
                
        \[
        L(z)
        =
        \mathbb{E}_{X\sim p_\theta(\cdot\mid z)}
        \left[\log p_\theta(X\mid z)\right]
        \]

        \[
        \widehat L(z)
        =
        \frac{1}{10}
        \sum_{k=1}^{10}
        \log p_\theta(x^{(k)}\mid z)
        \]
        
        """

        if isinstance(z_batch, (tuple, list)):

            # This selects the FIRST tuple/list entry, not an inferred conditioning entry.
            z_batch = z_batch[0]
        assert isinstance(z_batch, torch.Tensor), "z_batch must be torch.Tensor"
        device = z_batch.device
        B = z_batch.shape[0]
        localiz_list = []

        for i in range(B):
            z_i = z_batch[i].unsqueeze(0).to(device)
            z_rep = z_i.expand(number_monte_carlo_samples, -1, -1)
            samples, _= self.flow_sample(
                shape=(number_monte_carlo_samples, 3, 6),
                z=z_rep,
                sampling_timesteps=sampling_timesteps,
            )

            _, logp_nat = self.compute_likelihood(
                xdata=samples,
                z=z_rep,
                n_steps=20,
                use_exact_div=False,
                normalize_bits_per_dim=False,
            )

            localiz = logp_nat.mean()
            if normalize_bits_per_dim:
                d = 6
                localiz = localiz / (d * np.log(2))

            localiz_list.append(localiz)

        localiz_per_sample = torch.stack(localiz_list)
        batch_mean = localiz_per_sample.mean()

        # How many sets of poses can the model generate for the same scene.
        return localiz_per_sample, batch_mean

    @torch.no_grad()
    def compute_batch_var(
        self,
        z_batch,
        pose = None,
        number_monte_carlo_samples=10,
        sampling_timesteps=4,
    ):

        """
        Estimate the variance of final-frame translation distances from their mean.

        """

        if isinstance(z_batch, (tuple, list)):
            z_batch = z_batch[0]
        assert isinstance(z_batch, torch.Tensor), "z_batch must torch.Tensor"
        device = z_batch.device
        B = z_batch.shape[0]
        var_list = []

        for i in range(B):
            z_i = z_batch[i].unsqueeze(0).to(device)
            z_rep = z_i.expand(number_monte_carlo_samples, -1, -1)
            samples, _= self.flow_sample(
                shape=(number_monte_carlo_samples, 3, 6),
                z=z_rep,
                sampling_timesteps=sampling_timesteps,
            )

            # REVIEW: tuple-style tensor indexing fails because samples is a trajectory list.
            pred_last = samples[:,-1,:]
            pred_t = pred_last[:, :3]
            mean_point = torch.mean(pred_t, dim=0)
            distances = torch.sqrt(torch.sum((pred_t - mean_point.unsqueeze(0))**2, dim=1))

            # This measures radial-distance variance, not positional spread; correction=1 needs at least two samples.
            final_variance_of_distances = torch.var(distances, correction=1)
            var_list.append(final_variance_of_distances)
        return torch.stack(var_list)


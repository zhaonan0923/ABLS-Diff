import math
import torch
from torch import device, nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
import numpy as np
from tqdm import tqdm
import cv2
from pytorch_msssim import ssim
# from .kmean_torch import kmeans_core
# from kmeans_pytorch import kmeans
from torchvision import transforms
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import MeanShift
from sklearn.cluster import DBSCAN
from sklearn.cluster import SpectralClustering

transform = transforms.Lambda(lambda t: (t + 1) / 2)


def _warmup_beta(linear_start, linear_end, n_timestep, warmup_frac):
    betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    warmup_time = int(n_timestep * warmup_frac)
    betas[:warmup_time] = np.linspace(
        linear_start, linear_end, warmup_time, dtype=np.float64)
    return betas


def make_beta_schedule(schedule, n_timestep, linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):
    if schedule == 'quad':
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5,
                            n_timestep, dtype=np.float64) ** 2
    elif schedule == 'linear':
        betas = np.linspace(linear_start, linear_end,
                            n_timestep, dtype=np.float64)
    elif schedule == 'warmup10':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.1)
    elif schedule == 'warmup50':
        betas = _warmup_beta(linear_start, linear_end,
                             n_timestep, 0.5)
    elif schedule == 'const':
        betas = linear_end * np.ones(n_timestep, dtype=np.float64)
    elif schedule == 'jsd':  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1. / np.linspace(n_timestep,
                                 1, n_timestep, dtype=np.float64)
    elif schedule == "cosine":
        timesteps = (
                torch.arange(n_timestep + 1, dtype=torch.float64) /
                n_timestep + cosine_s
        )
        alphas = timesteps / (1 + cosine_s) * math.pi / 2
        alphas = torch.cos(alphas).pow(2)
        alphas = alphas / alphas[0]
        betas = 1 - alphas[1:] / alphas[:-1]
        betas = betas.clamp(max=0.999)
    else:
        raise NotImplementedError(schedule)
    return betas


# gaussian diffusion trainer class

def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class GaussianDiffusion(nn.Module):
    def __init__(
            self,
            denoise_fn,
            image_size,
            channels=3,
            loss_type='l1',
            conditional=True,
            schedule_opt=None
    ):
        super().__init__()
        self.channels = channels
        self.image_size = image_size
        self.denoise_fn = denoise_fn
        self.loss_type = loss_type
        self.conditional = conditional
        if schedule_opt is not None:
            pass
            # self.set_new_noise_schedule(schedule_opt)

    def set_loss(self, device):
        if self.loss_type == 'l1':
            self.loss_func = nn.L1Loss(reduction='sum').to(device)
        elif self.loss_type == 'l2':
            self.loss_func = nn.MSELoss(reduction='sum').to(device)
        else:
            raise NotImplementedError()

    def gaussian_lowpass(self, x, kernel_size=7, sigma=1.5):
        B, C, H, W = x.shape
        device = x.device
        ax = torch.arange(kernel_size, device=device) - (kernel_size - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing='ij')
        kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()
        kernel = kernel[None, None, :, :]
        weight = kernel.repeat(C, 1, 1, 1)
        return F.conv2d(x, weight, padding=kernel_size // 2, groups=C)

    def hf_weight(self, t, T, p=2.0):
        s = (T - t) / T
        if s <= 0:
            return 0.0
        elif s >= 0.5:
            return 1.0
        else:
            u = s / 0.5
            return float(u ** p)
    def set_new_noise_schedule(self, schedule_opt, device):
        to_torch = partial(torch.tensor, dtype=torch.float32, device=device)

        betas = make_beta_schedule(
            schedule=schedule_opt['schedule'],
            n_timestep=schedule_opt['n_timestep'],
            linear_start=schedule_opt['linear_start'],
            linear_end=schedule_opt['linear_end'])
        betas = betas.detach().cpu().numpy() if isinstance(
            betas, torch.Tensor) else betas
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(
            np.append(1., alphas_cumprod))

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev',
                             to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod',
                             to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod',
                             to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod',
                             to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * \
                             (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance',
                             to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(
            np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

    def predict_start_from_noise(self, x_t, t, noise):
        return self.sqrt_recip_alphas_cumprod[t] * x_t - \
            self.sqrt_recipm1_alphas_cumprod[t] * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = self.posterior_mean_coef1[t] * \
                         x_start + self.posterior_mean_coef2[t] * x_t
        posterior_log_variance_clipped = self.posterior_log_variance_clipped[t]
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, condition_x=None):
        batch_size = x.shape[0]
        noise_level = torch.FloatTensor(
            [self.sqrt_alphas_cumprod_prev[t + 1]]).repeat(batch_size, 1).to(x.device)

        # 现在 denoise_fn 直接预测 x0
        if condition_x is not None:
            x_recon = self.denoise_fn(torch.cat([condition_x, x], dim=1), noise_level)
        else:
            x_recon = self.denoise_fn(x, noise_level)

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_log_variance = self.q_posterior(
            x_start=x_recon, x_t=x, t=t)
        return model_mean, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, clip_denoised=True, condition_x=None):
        model_mean, model_log_variance = self.p_mean_variance(
            x=x, t=t, clip_denoised=clip_denoised, condition_x=condition_x)
        noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
        # print(model_log_variance)
        # print(model_log_variance.shape)
        return model_mean + noise * (0.5 * model_log_variance).exp()


    @torch.no_grad()
    def p_sample_loop(self, x_in, continous=False,x_gt1=None):
        device = self.betas.device
        T = self.num_timesteps

        x = x_in  # 原始 LQ
        img = torch.randn_like(x)
        ret_img = x
        x0_pred_target=None

        for i in tqdm(reversed(range(0, T)), desc='sampling loop time step', total=T):

            # # ====== 新增：condition 的 SNR-aware 频率注入 ======
            # w_hf = self.hf_weight(i, T)
            #
            # LQ_lf = self.gaussian_lowpass(x)#用了低频的分解后的做的
            # LQ_hf = x - LQ_lf
            # LQ_cond = LQ_lf + w_hf * LQ_hf
            # ===============================================

            img = self.p_sample(
                img,
                i,
                condition_x=x # 帆用的LQ_cond，没有道理，改为x
            )

            if x_gt1 is not None and x_gt1.numel()!=0:
                t = i
                B, C, H, W = x_gt1.shape
                continuous = torch.FloatTensor(
                    np.random.uniform(
                        self.sqrt_alphas_cumprod_prev[t- 1],
                        self.sqrt_alphas_cumprod_prev[t],
                        size=B
                    )
                ).to(x_gt1.device).view(B, 1)

                noise = torch.randn_like(x_gt1)
                x_noisy = self.q_sample(
                    x_start=x_gt1,
                    continuous_sqrt_alpha_cumprod=continuous.view(-1, 1, 1, 1),
                    noise=noise
                )
                cond = torch.cat([x_in, x_noisy], dim=1)
                x0_pred = self.denoise_fn(cond, continuous)

                x_lf = self.gaussian_lowpass(x_gt1)
                x_hf = x_gt1 - x_lf
                w_hf = self.hf_weight(t, T, p=2.0)
                x0_target = x_lf + w_hf * x_hf
                x0_target = torch.cat([x_gt1, x0_pred, x0_target], dim=-1)  # 在宽度方向上拼接 [x0 x0_pred 修改后的x0]

            if i % 2 == 0:
                ret_img = torch.cat([ret_img, img], dim=0)
                if x_gt1 is not None and x_gt1.numel()!=0:
                    x0_pred_target = torch.cat([x0_pred_target, x0_target], dim=-2) if x0_pred_target is not None else x0_target

        return (ret_img if continous else ret_img[-1], x0_pred_target)

    @torch.no_grad()
    def sample(self, batch_size=1, continous=False):
        image_size = self.image_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, image_size, image_size), continous)

    @torch.no_grad()
    def super_resolution(self, x_in, continous=False,x_gt=None):
        return self.p_sample_loop(x_in, continous, x_gt)

    def q_sample(self, x_start, continuous_sqrt_alpha_cumprod, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return (
                continuous_sqrt_alpha_cumprod * x_start +
                (1 - continuous_sqrt_alpha_cumprod ** 2).sqrt() * noise
        )

    def draw_features(self, x, savename):
        img = x[0, 0, :, :]
        pmin = np.min(img)
        pmax = np.max(img)
        img = ((img - pmin) / (pmax - pmin + 0.000001)) * 255
        img = img.astype(np.uint8)
        img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
        cv2.imwrite(savename, img)

    def predict_start(self, x_t, continuous_sqrt_alpha_cumprod, noise):
        return (1. / continuous_sqrt_alpha_cumprod) * x_t - \
            (1. / continuous_sqrt_alpha_cumprod ** 2 - 1).sqrt() * noise



    def global_aware_losses(self, x_in, noise=None):
        """
        Global-aware loss with:
        - v-prediction loss
        - low-frequency luminance + color supervision
        - high-frequency reconstruction
        """

        # ============================================================
        # 1. Prepare GT and basic settings
        # ============================================================
        x_start = x_in['GT']  # [B, C, H, W]
        B, C, H, W = x_start.shape

        T = self.num_timesteps
        time_segments = [
            (1, T // 4),
            (T // 4, T // 2),
            (T // 2, 3 * T // 4),
            (3 * T // 4, T)
        ]

        total_loss_pix = 0.0
        total_loss_freq = 0.0

        # ============================================================
        # 2. Helper functions (local, semantic)
        # ============================================================
        def to_gray(x):
            """Convert RGB image to luminance (grayscale)."""
            return (
                    0.299 * x[:, 0:1] +
                    0.587 * x[:, 1:2] +
                    0.114 * x[:, 2:3]
            )

        def angle(a, b): # a和b的维度 b×H×W            """Angular difference between two single-channel images."""
            dot = torch.sum(a * b, dim=[1, 2]) # dot维度b
            norm = torch.sqrt(torch.sum(a * a, dim=[1, 2])) * \
                   torch.sqrt(torch.sum(b * b, dim=[1, 2]))    # norm维度b
            cos = torch.clamp(dot / (norm + 1e-8), -1.0, 1.0)
            return torch.acos(cos)  #返回b个数

        def color_loss(pred, gt): # 例如pred和gt的维度 b×H×W
            """Summed angular color loss over RGB channels."""
            return torch.mean(
                angle(pred[:, 0], gt[:, 0]) +  # b个数， b分别是b幅图的在颜色0上角度差异
                angle(pred[:, 1], gt[:, 1]) +
                angle(pred[:, 2], gt[:, 2])
            )

        # ============================================================
        # 3. Main loop over diffusion time segments
        # ============================================================
        loss_pixs=[]
        for (t_min, t_max) in time_segments:

            # --------------------------------------------------------
            # 3.1 Sample timestep and noise level
            # --------------------------------------------------------
            t = np.random.randint(t_min, t_max + 1)

            continuous = torch.FloatTensor(
                np.random.uniform(
                    self.sqrt_alphas_cumprod_prev[t - 1],
                    self.sqrt_alphas_cumprod_prev[t],
                    size=B
                )
            ).to(x_start.device).view(B, 1)

            noise = torch.randn_like(x_start)
            x_noisy = self.q_sample(
                x_start=x_start,
                continuous_sqrt_alpha_cumprod=continuous.view(-1, 1, 1, 1),
                noise=noise
            )

            # --------------------------------------------------------
            # 3.2 Predict x0
            # --------------------------------------------------------
            w_hf = self.hf_weight(t, T, p=2.0)

            if not self.conditional:
                x0_pred = self.denoise_fn(x_noisy, continuous)
            else:
                cond = torch.cat([x_in['LQ'], x_noisy], dim=1)
                x0_pred = self.denoise_fn(cond, continuous)

            # --------------------------------------------------------
            # 3.3 Construct frequency-aware x0 target
            # --------------------------------------------------------
            # x_lf = self.gaussian_lowpass(x_start)
            # x_hf = x_start - x_lf
            # x0_target = x_lf + w_hf * x_hf

            x0_target = x_start

            # --------------------------------------------------------
            # 3.4 v-prediction loss
            # --------------------------------------------------------
            alpha_bar = continuous ** 2
            sigma = torch.sqrt(1.0 - alpha_bar + 1e-8)
            B_t = (1 / (sigma + 1e-8)).view(-1, 1, 1, 1)
            B_t = torch.clamp(B_t, max=10.0)

            v_pred = B_t * (x0_pred - x0_target)
            loss_pix = self.loss_func(v_pred, torch.zeros_like(v_pred)) * 10
            loss_pixs.append(loss_pix /B_t)
            total_loss_pix += loss_pix

            # --------------------------------------------------------
            # 3.5 Frequency-aware reconstruction losses
            # --------------------------------------------------------
            x0_pred_lf = self.gaussian_lowpass(x0_pred)
            x0_pred_hf = x0_pred - x0_pred_lf

            # >>> MODIFIED START: re-split the "new x0" (low + added high) by blur, then compare
            x0_new = x0_target  # new x0 = (low-freq) + w_hf*(high-freq at this timestep)
            x0_new_lf = self.gaussian_lowpass(x0_new)
            x0_new_hf = x0_new - x0_new_lf
            # >>> MODIFIED END

            # Low-frequency luminance loss
            Y_pred = to_gray(x0_pred_lf)
            # >>> MODIFIED: compare to x0_new_lf (blur-separated from new x0)
            Y_gt = to_gray(x0_new_lf)
            L_lum = self.loss_func(Y_pred, Y_gt)

            # Low-frequency color loss (angular)
            # >>> MODIFIED: compare to x0_new_lf
            L_col = color_loss(x0_pred_lf, x0_new_lf)

            # High-frequency reconstruction loss
            # >>> MODIFIED: compare to x0_new_hf (blur-separated from new x0)
            L_hf = self.loss_func(x0_pred_hf, x0_new_hf)

            # --------------------------------------------------------
            # 3.6 Combine frequency losses (unchanged formulation)
            # --------------------------------------------------------
            L_lf = L_lum + L_col
            loss_freq = w_hf * L_hf + (2 - w_hf) * L_lf
            total_loss_freq += loss_freq

        # ============================================================
        # 4. Aggregate losses
        # ============================================================
        final_loss_pix = total_loss_pix / 4.0
        final_loss_freq = total_loss_freq / 4.0

        return final_loss_pix, final_loss_freq * 2,loss_pixs

    def forward(self, x, *args, **kwargs):
        return self.global_aware_losses(x, *args, **kwargs)

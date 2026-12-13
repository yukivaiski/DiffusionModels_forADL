import torch
import torch.nn.functional as F

from ex02_helpers import extract


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # TODO (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    steps = timesteps + 1  # we need one more because we calculate ratios between alphas
    x = torch.linspace(0, timesteps, steps)

    alphas_cum = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cum = alphas_cum / alphas_cum[0]  # ensures that alpha starts at 1

    betas = 1 - (alphas_cum[1:] / alphas_cum[:-1])

    return torch.clip(betas, 0, 0.999)


def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # Note that it saturates fairly fast for values -x << 0 << +x
    x = torch.linspace(-6, 6, timesteps)
    betas = torch.sigmoid(x)
    betas = beta_start + betas * (beta_end - beta_start)

    return betas


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps)

        # TODO (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # Note that the function torch.cumprod may be of help

        # define alphas
        # TODO
        self.alphas = 1 - self.betas  # how much of image is still there
        self.alphas_product = torch.cumprod(self.alphas, dim=0)  # over all timesteps
        self.sqrt_alphas_product = torch.sqrt(self.alphas_product)
        self.noise_coef = torch.sqrt(1 - self.alphas_product)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        # TODO
        self.sqrt_backwards_beta = torch.sqrt(1 / self.alphas)
        self.alphas_product_old = F.pad(self.alphas_product[:-1],
                                        (1, 0),
                                        value=1
                                        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # TODO
        self.sqrt_backwards_alpha = torch.sqrt(1.0 / self.alphas)
        self.posterior_var = (self.betas * (1 - self.alphas_product_old) / (1 - self.alphas_product))
        for attr in (
                "betas",
                "alphas",
                "alphas_product",
                "sqrt_alphas_product",
                "noise_coef",
                "sqrt_backwards_beta",
                "alphas_product_old",
                "sqrt_backwards_alpha",
                "posterior_var",
        ):
            setattr(self, attr, getattr(self, attr).to(self.device))

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, y=None, guidance_factor=None, null_class=10):
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension

        # assuming model takes a batch of images and time encoding and returns a noise tensor for them
        if y is not None and guidance_factor is not None:
            # classifier-free guidance
            # predict the noise once with the target class and once with the null class (no class)
            null_labels = torch.full_like(y, null_class)
            noise_cond = model(x, t, y)
            noise_uncond = model(x, t, null_labels)

            # move from the unconditional prediction towards the conditional one
            # guidance_factor = 0 -> unconditional, 1 -> conditional, > 1 -> extrapolate towards the class
            predicted_noise = noise_uncond + guidance_factor * (noise_cond - noise_uncond)
        elif y is not None:
            predicted_noise = model(x, t, y)
        else:
            predicted_noise = model(x, t)

        # only because we are dealing with batches, so we need to do some reshaping..
        # Reshape scalars from [t_index] to [1, 1, 1, ...] so they broadcast across the batch [B, C, H, W]
        broadcast_shape = (1,) + (1,) * (x.ndim - 1)

        # alpha, alpha_product and beta at a certain index for entire batch size
        sqrt_recip_alpha = self.sqrt_backwards_alpha[t_index].reshape(broadcast_shape)
        beta = self.betas[t_index].reshape(broadcast_shape)
        noise_coef = self.noise_coef[t_index].reshape(broadcast_shape)

        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean

        # mean for x_t-1
        x_prev_mean = sqrt_recip_alpha * (x - (beta / noise_coef) * predicted_noise)

        # variance as beta_t
        # using posterior var instead of beta_t
        var = self.posterior_var[t_index].reshape(broadcast_shape)

        # TODO (2.2): The method should return the image at timestep t-1.
        if t_index > 0:
            z = torch.randn_like(x)
            return x_prev_mean + torch.sqrt(var) * z
        # We don't return noise for the final step
        return x_prev_mean

    # Algorithm 2 (including returning all images)
    def sample(self, model, image_size, batch_size=16, channels=3, y=None, return_all_images=False):
        model.eval()
        img = torch.randn((batch_size, channels, image_size, image_size), device=self.device)
        imgs = [img] if return_all_images else None

        for t_index in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), t_index, device=self.device, dtype=torch.long)
            img = self.p_sample(model, img, t, t_index, y=y)
            if return_all_images:
                imgs.append(img)

        if return_all_images:
            return imgs
        return img

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)

        sqrt_alphas_product_t = extract(self.sqrt_alphas_product, t, x_zero.shape)
        noise_coef_t = extract(self.noise_coef, t, x_zero.shape)  # extracting coefficients for t

        return (
                sqrt_alphas_product_t * x_zero + noise_coef_t * noise
        )

    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1", label=None):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)

        x_noisy = self.q_sample(x_zero=x_zero, t=t, noise=noise)
        predicted_noise = denoise_model(x_noisy, t, label)

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = F.mse_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()

        return loss

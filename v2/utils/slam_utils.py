import torch

_LAT_WEIGHT_CACHE = {}


def get_lat_weight(h, device, dtype):
    key = (h, str(device), dtype)
    w = _LAT_WEIGHT_CACHE.get(key)
    if w is None:
        y = torch.arange(h, device=device, dtype=dtype)
        lat = (torch.pi / h) * (y - h / 2.0)
        w = torch.cos(lat).view(1, h, 1).contiguous()
        _LAT_WEIGHT_CACHE[key] = w
    return w


def _get_cached_pano_weight(config, viewpoint, gt_image):
    _, h, w = gt_image.shape
    thresh = config["Training"]["rgb_boundary_threshold"]
    cache_key = (thresh, h, w, str(gt_image.device), gt_image.dtype)
    cached_key = getattr(viewpoint, "_cached_rgb_weight_key", None)
    if cached_key == cache_key and getattr(viewpoint, "_cached_rgb_weight", None) is not None:
        return viewpoint._cached_rgb_weight

    lat_w = get_lat_weight(h, gt_image.device, gt_image.dtype)
    # Note: when thresh < 0 (e.g. -0.05) and gt_image >= 0, all pixels pass;
    # keep exact condition for generality and cache it once per camera!
    if thresh < 0.0 and viewpoint.mask is None:
        # Broadcastable (1, h, 1) — avoids materializing a full (1, h, w) buffer!
        weight = lat_w
    else:
        rgb_pixel_mask = (gt_image.sum(dim=0) > thresh).to(dtype=gt_image.dtype).view(1, h, w)
        if viewpoint.mask is not None:
            if viewpoint.mask.device != gt_image.device:
                viewpoint.mask = viewpoint.mask.to(gt_image.device)
            rgb_pixel_mask = rgb_pixel_mask * viewpoint.mask
        weight = rgb_pixel_mask * lat_w

    viewpoint._cached_rgb_weight_key = cache_key
    viewpoint._cached_rgb_weight = weight
    return weight


def image_gradient(image):
    c = image.shape[0]
    conv_y = torch.tensor(
        [[0, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=torch.float32, device=image.device
    )
    conv_x = torch.tensor(
        [[0, 0, 0], [0, 1, -1], [0, 0, 0]], dtype=torch.float32, device=image.device
    )
    F_conv = torch.nn.functional.conv2d
    image_padded = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="replicate")
    grad_x = F_conv(image_padded.unsqueeze(0), conv_x.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c).squeeze(0)
    grad_y = F_conv(image_padded.unsqueeze(0), conv_y.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c).squeeze(0)
    return grad_x, grad_y


def image_gradient_mask(image, eps=0.01):
    c = image.shape[0]
    conv_y = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=image.device)
    conv_x = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=image.device)
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    p_img = torch.abs(p_img) > eps
    img_grad_v = torch.nn.functional.conv2d(p_img.float(), conv_x.repeat(c, 1, 1, 1), groups=c)
    img_grad_h = torch.nn.functional.conv2d(p_img.float(), conv_y.repeat(c, 1, 1, 1), groups=c)
    return img_grad_v[0] == torch.sum(conv_x), img_grad_h[0] == torch.sum(conv_y)


def depth_reg(depth, gt_image, huber_eps=0.1, mask=None):
    mask_v, mask_h = image_gradient_mask(depth)
    gray_grad_v, gray_grad_h = image_gradient(gt_image.mean(dim=0, keepdim=True))
    depth_grad_v, depth_grad_h = image_gradient(depth)
    gray_grad_v, gray_grad_h = gray_grad_v[mask_v], gray_grad_h[mask_h]
    depth_grad_v, depth_grad_h = depth_grad_v[mask_v], depth_grad_h[mask_h]

    w_h = torch.exp(-10 * gray_grad_h**2)
    w_v = torch.exp(-10 * gray_grad_v**2)
    err = (w_h * torch.abs(depth_grad_h)).mean() + (w_v * torch.abs(depth_grad_v)).mean()
    return err


def get_loss_tracking(config, image, depth, opacity, viewpoint, initialization=False):
    image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    if config["Training"]["monocular"]:
        return get_loss_tracking_rgb(config, image_ab, depth, opacity, viewpoint)
    return get_loss_tracking_rgbd(config, image_ab, depth, opacity, viewpoint)


def get_loss_tracking_rgb(config, image, depth, opacity, viewpoint):
    """Cached sphere-consistent L_pano RGB tracking loss."""
    gt_image = viewpoint.original_image
    if gt_image.device.type != "cuda":
        gt_image = gt_image.cuda()
        viewpoint.original_image = gt_image

    weight = _get_cached_pano_weight(config, viewpoint, gt_image)
    l1 = opacity * torch.abs((image - gt_image) * weight)
    return l1.mean()


def get_loss_tracking_rgbd(config, image, depth, opacity, viewpoint, initialization=False):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    gt_depth = torch.from_numpy(viewpoint.depth).to(dtype=torch.float32, device=image.device)[None]
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    opacity_mask = (opacity > 0.95).view(*depth.shape)

    l1_rgb = get_loss_tracking_rgb(config, image, depth, opacity, viewpoint)
    depth_mask = depth_pixel_mask * opacity_mask
    l1_depth = torch.abs(depth * depth_mask - gt_depth * depth_mask)
    return alpha * l1_rgb + (1 - alpha) * l1_depth.mean()


def get_loss_mapping(config, image, depth, viewpoint, opacity, initialization=False):
    if initialization:
        image_ab = image
    else:
        image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    if config["Training"]["monocular"]:
        return get_loss_mapping_rgb(config, image_ab, depth, viewpoint)
    return get_loss_mapping_rgbd(config, image_ab, depth, viewpoint)


def get_loss_mapping_rgb(config, image, depth, viewpoint):
    """Cached sphere-consistent L_pano RGB mapping loss."""
    gt_image = viewpoint.original_image
    if gt_image.device.type != "cuda":
        gt_image = gt_image.cuda()
        viewpoint.original_image = gt_image

    weight = _get_cached_pano_weight(config, viewpoint, gt_image)
    l1_rgb = torch.abs((image - gt_image) * weight)
    return l1_rgb.mean()


def get_loss_mapping_rgbd(config, image, depth, viewpoint, initialization=False):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    gt_image = viewpoint.original_image.cuda()
    gt_depth = torch.from_numpy(viewpoint.depth).to(dtype=torch.float32, device=image.device)[None]
    rgb_pixel_mask = (gt_image.sum(dim=0) > config["Training"]["rgb_boundary_threshold"]).view(*depth.shape)
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)

    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)
    return alpha * l1_rgb.mean() + (1 - alpha) * l1_depth.mean()


def get_median_depth(depth, opacity=None, mask=None, return_std=False):
    opacity_2d = opacity.squeeze(0).detach() if opacity is not None else None
    depth_d = depth.detach()
    valid = depth_d > 0
    if opacity_2d is not None:
        valid = torch.logical_and(valid, opacity_2d > 0.95)
    if mask is not None:
        valid = torch.logical_and(valid, mask)

    # Subsample for median/std on high-res (960p/2K/4K) to avoid large-element sort overhead
    if depth_d.numel() > 500_000:
        d_sub = depth_d[..., ::4, ::4]
        v_sub = valid[..., ::4, ::4]
        valid_depth = d_sub[v_sub]
        if valid_depth.numel() == 0:
            valid_depth = depth_d[valid]
    elif depth_d.numel() > 100_000:
        d_sub = depth_d[..., ::2, ::2]
        v_sub = valid[..., ::2, ::2]
        valid_depth = d_sub[v_sub]
        if valid_depth.numel() == 0:
            valid_depth = depth_d[valid]
    else:
        valid_depth = depth_d[valid]

    if return_std:
        return valid_depth.median(), valid_depth.std(), valid
    return valid_depth.median()

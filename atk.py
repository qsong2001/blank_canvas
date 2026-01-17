import numpy as np
from scipy.ndimage import label, binary_fill_holes
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.autograd import grad

from atk_setting import *



def pgd_attack(args, predictor, image, input_points, input_label, device, 
               epsilon, neg_threshold=-10, num_steps=100, relative_step_size=0.01,
               add_noise=True, noise_std_range=(5, 10), batch_size=1,
               w_point=10.0, w_neg=1, w_low_freq=0.1, w_high_freq=0.01,
               target_Y=1, use_frequency=True, use_dwt=True, wave='haar'):
    """
    Enhanced PGD attack with frequency domain analysis and multi-component loss function
    
    Args:
        args: Attack parameters
        predictor: SAM predictor
        image: Input image
        input_points: Input point coordinates
        input_label: Point labels
        device: Computation device
        epsilon: Attack strength
        neg_threshold: Negative threshold
        num_steps: Number of attack steps
        relative_step_size: Relative step size
        add_noise: Whether to add noise
        noise_std_range: Noise standard deviation range
        batch_size: Batch size
        w_point: Point loss weight
        w_neg: Negative region loss weight
        w_low_freq: Low frequency loss weight
        w_high_freq: High frequency loss weight
        target_Y: Target value
        use_frequency: Whether to use frequency domain analysis
        use_dwt: Whether to use DWT
        wave: Wavelet type
    """
    
    epsilon = torch.full((1,), epsilon, dtype=torch.float, device=device)
    print(f'PGD Attack: Image size {image.shape}, epsilon={epsilon.item()}')
    
    adv_loss, adv_image = _pgd_attack_inner(
        args=args,
        predictor=predictor,
        image=image,
        input_points=input_points,
        input_label=input_label,
        device=device,
        epsilon=epsilon,
        neg_threshold=neg_threshold,
        num_steps=num_steps,
        relative_step_size=relative_step_size,
        add_noise=add_noise,
        noise_std_range=noise_std_range,
        batch_size=batch_size,
        w_point=w_point,
        w_neg=w_neg,
        w_low_freq=w_low_freq,
        w_high_freq=w_high_freq,
        target_Y=target_Y,
        use_frequency=use_frequency,
        use_dwt=use_dwt,
        wave=wave,
        random_init=True
    )
    
    return adv_image

def _pgd_attack_inner(args, predictor, image, input_points, input_label, device, epsilon,
                      neg_threshold=-10, num_steps=100, relative_step_size=0.01,
                      add_noise=True, noise_std_range=(5, 10), batch_size=1,
                      w_point=1.0, w_neg=0.1, w_low_freq=1.0, w_high_freq=0.01,
                      target_Y=-1, use_frequency=True, use_dwt=True, wave='haar', random_init=False):
    """
    Internal PGD attack function with frequency domain analysis
    """
    
    # Prepare image
    input_image = predictor.transform.apply_image(image)
    torch_image = torch.as_tensor(input_image, dtype=torch.float32, device=device)
    
    rows, cols, channels = torch_image.shape
    torch_image = torch_image.permute(2, 0, 1).contiguous()[None, :, :, :]
    
    # Normalize image for frequency domain analysis
    if use_frequency:
        benign_img_norm = torch_image / 255.0
    
    # Set boundaries
    batch_view = lambda tensor: tensor.view(1, *[1] * (torch_image.ndim - 1))
    neg_inputs = -torch_image
    one_minus_inputs = 255. - torch_image
    
    # Initialize perturbation
    step_size = epsilon * relative_step_size
    delta = torch.zeros_like(torch_image, requires_grad=True)
    
    if random_init:
        delta.data.uniform_().sub_(0.5).mul_(2 * batch_view(epsilon))
    
    # Initialize frequency domain transforms
    if use_frequency:
        dwt = DWT_2D(wavename=wave)
        idwt = IDWT_2D(wavename=wave)
        idwt_ll = IDWT_2D_tiny(wavename=wave)
        freq_loss = nn.MSELoss(reduction='sum')
    
    # Create target Y
    H, W = image.shape[:2]
    Y = torch.ones([1, 1, H, W]).to(device, torch.float32) * target_Y
    Y_bin = Y.bool()
    
    # Calculate frequency domain references
    if use_frequency:
        with torch.no_grad():
            inputs_ll, inputs_hl, inputs_lh, inputs_hh = dwt(benign_img_norm)
    
    # Attack loop
    for i in range(num_steps):
        # Adversarial image
        adv_image = torch_image + delta
        
        # Frequency domain loss
        freq_loss_value = 0
        if use_frequency:
            adv_norm = adv_image / 255.0
            adv_ll, adv_hl, adv_lh, adv_hh = dwt(adv_norm)
            
            # Reconstruct low and high frequencies
            input_img_ll = idwt_ll(inputs_ll)
            adv_img_ll = idwt_ll(adv_ll)
            
            # Note: This may need adjustment, original code used zero padding
            # Low frequency loss: Keep similar to original image
            low_freq_loss = freq_loss(adv_img_ll, input_img_ll)
            
            # High frequency loss: Increase high frequency differences
            input_img_hh = idwt(torch.zeros_like(inputs_ll), 
                              torch.zeros_like(inputs_hl), 
                              torch.zeros_like(inputs_lh), 
                              inputs_hh)
            adv_img_hh = idwt(torch.zeros_like(adv_ll), 
                            torch.zeros_like(adv_hl), 
                            torch.zeros_like(adv_lh), 
                            adv_hh)
            high_freq_loss = freq_loss(adv_img_hh, input_img_hh)
            
            freq_loss_value = low_freq_loss * w_low_freq + high_freq_loss * w_high_freq
        
        # Add noise
        if add_noise:
            with torch.no_grad():
                noise_std = random.uniform(noise_std_range[0], noise_std_range[1])
                gaussian_noise = torch.normal(0, noise_std, size=adv_image.shape).to(device=device)
            adv_image_noisy = adv_image + gaussian_noise
        else:
            adv_image_noisy = adv_image
        
        # Prepare image
        adv_image_resized = F.interpolate(adv_image_noisy, size=(image.shape[0], image.shape[1]), 
                                         mode='bilinear', align_corners=False)
        adv_image_resized = F.interpolate(adv_image_resized, size=(rows, cols), 
                                         mode='bilinear', align_corners=False)
        
        # Set image
        predictor.set_torch_image(adv_image_resized, image.shape[:2])
        
        # Point loss
        num_points = input_points.shape[0]
        point_loss_total = 0.0
        
        # Batch processing
        for j in range(0, num_points, batch_size):
            end_idx = min(j + batch_size, num_points)
            batch_points = input_points[j:end_idx]
            
            for input_point in batch_points:
                masks, scores, logits = predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=True,
                    return_logits=True
                )
                
                # Multi-component loss calculation
                mask = masks[0]
                
                # Point loss

                point_loss_total += F.mse_loss(mask, torch.full_like(mask, neg_threshold))
                

                del masks, scores, logits
        
        # Average point loss
        avg_point_loss = point_loss_total / num_points if num_points > 0 else 0
        
        # Total loss
        total_loss = w_point * avg_point_loss
        if use_frequency:
            total_loss += freq_loss_value
        
        # Calculate gradient
        grad = torch.autograd.grad(total_loss, delta, only_inputs=True, retain_graph=False)[0]
        
        # Update perturbation
        delta.data.add_(-batch_view(step_size) * grad.sign())
        delta.data.clamp_(min=batch_view(-epsilon), max=batch_view(epsilon))
        delta.data.clamp_(min=neg_inputs, max=one_minus_inputs)
        
        print(f'Step {i+1}/{num_steps}: Total loss={total_loss.item():.4f}, '
              f'Point loss={avg_point_loss.item():.4f}, '
              f'Frequency loss={freq_loss_value.item() if use_frequency and use_dwt else 0:.4f}')
        
        torch.cuda.empty_cache()
    
    # Generate final adversarial image
    adv_final = torch_image + delta
    adv_final = torch.clamp(adv_final, 0, 255)
    adv_final = F.interpolate(adv_final, size=(image.shape[0], image.shape[1]), 
                            mode='bilinear', align_corners=False)
    
    return total_loss, adv_final

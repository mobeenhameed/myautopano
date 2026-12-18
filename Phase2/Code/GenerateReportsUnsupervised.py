#!/usr/bin/env python
"""
Generate comprehensive reports for unsupervised homography model.
Includes visualizations, statistics, and comparisons.
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from tqdm import tqdm
import argparse
import glob
from tensorboard.backend.event_processing import event_accumulator

sys.dont_write_bytecode = True

from Network.Network import UnsupervisedHomographyModel
from Misc.DataUtils import generate_homography_pair, stack_patch_pair


def load_unsupervised_model(checkpoint_path, device, patch_size=(128, 128)):
    """Load unsupervised model from checkpoint.
    
    """
    model = UnsupervisedHomographyModel(dropout=0.3).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def load_tensorboard_logs(logs_path):
    """
    Load training metrics from TensorBoard event files
    
    Args:
        logs_path: Path to TensorBoard logs directory
    
    Returns:
        dict with 'train_loss', 'val_loss', 'loss_per_iter' as lists
    """
    print("\nLoading TensorBoard logs...")
    
    # Find the latest event file
    event_files = glob.glob(os.path.join(logs_path, 'events.out.tfevents.*'))
    if not event_files:
        print(f"Warning: No TensorBoard event files found in {logs_path}")
        return None
    
    # Use the latest event file
    latest_event = max(event_files, key=os.path.getmtime)
    print(f"  Using event file: {os.path.basename(latest_event)}")
    
    # Load event accumulator
    ea = event_accumulator.EventAccumulator(latest_event)
    ea.Reload()
    
    metrics = {
        'train_loss': [],
        'val_loss': [],
        'loss_per_iter': [],
        'train_epochs': [],
        'val_epochs': [],
        'iter_steps': []
    }
    
    # Get available scalar tags
    tags = ea.Tags().get('scalars', [])
    print(f"  Available tags: {tags}")
    
    # Extract metrics - check for both supervised and unsupervised naming conventions
    if 'LossPerEpoch/Train' in tags:
        events = ea.Scalars('LossPerEpoch/Train')
        metrics['train_loss'] = [e.value for e in events]
        metrics['train_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['train_loss'])} train loss values")
    elif 'PhotometricLoss/Train' in tags:
        events = ea.Scalars('PhotometricLoss/Train')
        metrics['train_loss'] = [e.value for e in events]
        metrics['train_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['train_loss'])} train photometric loss values")
    
    if 'LossPerEpoch/Validation' in tags:
        events = ea.Scalars('LossPerEpoch/Validation')
        metrics['val_loss'] = [e.value for e in events]
        metrics['val_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['val_loss'])} validation loss values")
    elif 'PhotometricLoss/Validation' in tags:
        events = ea.Scalars('PhotometricLoss/Validation')
        metrics['val_loss'] = [e.value for e in events]
        metrics['val_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['val_loss'])} validation photometric loss values")
    
    if 'LossEveryIter' in tags:
        events = ea.Scalars('LossEveryIter')
        metrics['loss_per_iter'] = [e.value for e in events]
        metrics['iter_steps'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['loss_per_iter'])} iteration loss values")
    
    return metrics


def test_on_samples(model, test_images_dir, patch_size=(128, 128), 
                   num_samples=100, rho=32, device='cuda', samples_per_image=10):
    """
    Test model on random samples and collect statistics
    """
    
    image_files = sorted(glob.glob(os.path.join(test_images_dir, '*.jpg')))
    if len(image_files) == 0:
        print(f"No images found in {test_images_dir}")
        return None
    
    print(f"\nTesting on {len(image_files)} images...")
    
    MP, NP = patch_size
    all_errors = []
    per_image_errors = {}
    sample_data = []
    
    model.eval()
    with torch.no_grad():
        samples_collected = 0
        for img_path in tqdm(image_files, desc="Processing images"):
            if samples_collected >= num_samples:
                break
            
            img_name = os.path.basename(img_path)
            IA = np.float32(cv2.imread(img_path))
            if IA is None:
                continue
            
            IA = IA / 255.0  # Normalize
            M, N = IA.shape[0], IA.shape[1]
            
            if M < MP + 2 * rho or N < NP + 2 * rho:
                continue
            
            # Generate samples from this image
            image_errors = []
            for _ in range(min(samples_per_image, num_samples - samples_collected)):
                try:
                    PA, PB, H4Pt_gt, debug = generate_homography_pair(
                        IA, patch_size=patch_size, rho=rho, 
                        max_translation=0, return_debug=True
                    )
                    
                    # Prepare inputs
                    stacked = stack_patch_pair(PA, PB)
                    stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
                    PA_tensor = torch.from_numpy(PA).permute(2, 0, 1).unsqueeze(0).to(device)
                    
                    # Forward pass (model uses local patch coords internally)
                    H4Pt_pred, warped_PA, H = model(stacked_tensor, PA_tensor)
                    H4Pt_pred = H4Pt_pred.cpu().numpy()[0]
                    
                    # Compute corner error
                    pred_corners = H4Pt_pred.reshape(4, 2)
                    gt_corners = H4Pt_gt.reshape(4, 2)
                    corner_errors = np.linalg.norm(pred_corners - gt_corners, axis=1)
                    mean_error = corner_errors.mean()
                    
                    all_errors.append(mean_error)
                    image_errors.append(mean_error)
                    
                    # Save some samples for visualization
                    if len(sample_data) < 10:
                        CA = debug['CA']
                        sample_data.append({
                            'PA': PA,
                            'PB': PB,
                            'warped_PA': warped_PA[0].cpu().permute(1, 2, 0).numpy(),
                            'H4Pt_pred': H4Pt_pred,
                            'H4Pt_gt': H4Pt_gt,
                            'error': mean_error,
                            'CA': CA,
                            'CB_pred': CA + pred_corners,
                            'CB_gt': CA + gt_corners
                        })
                    
                    samples_collected += 1
                    
                except (ValueError, Exception) as e:
                    continue
            
            # Store per-image average error
            if image_errors:
                per_image_errors[img_name] = np.mean(image_errors)
    
    return {
        'errors': np.array(all_errors),
        'per_image_errors': per_image_errors,
        'samples': sample_data
    }


def plot_train_loss(metrics, output_dir):
    """Plot training loss over epochs"""
    if not metrics['train_loss']:
        print("Warning: No training loss data available")
        return
    
    plt.figure(figsize=(10, 6))
    epochs = metrics['train_epochs'] if metrics['train_epochs'] else range(len(metrics['train_loss']))
    plt.plot(epochs, metrics['train_loss'], 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Photometric Loss', fontsize=12)
    plt.title('Training Loss over Epochs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'train_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Training loss plot saved to: {save_path}")


def plot_val_loss(metrics, output_dir):
    """Plot validation loss over epochs"""
    if not metrics['val_loss']:
        print("Warning: No validation loss data available")
        return
    
    plt.figure(figsize=(10, 6))
    epochs = metrics['val_epochs'] if metrics['val_epochs'] else range(len(metrics['val_loss']))
    plt.plot(epochs, metrics['val_loss'], 'r-', linewidth=2, marker='s', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Photometric Loss', fontsize=12)
    plt.title('Validation Loss over Epochs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'val_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Validation loss plot saved to: {save_path}")


def plot_combined_loss(metrics, output_dir):
    """Plot combined train and validation loss"""
    if not metrics['train_loss'] and not metrics['val_loss']:
        print("Warning: No loss data available for combined plot")
        return
    
    plt.figure(figsize=(10, 6))
    
    if metrics['train_loss']:
        epochs_train = metrics['train_epochs'] if metrics['train_epochs'] else range(len(metrics['train_loss']))
        plt.plot(epochs_train, metrics['train_loss'], 'b-', linewidth=2, marker='o', 
                markersize=4, label='Training Loss')
    
    if metrics['val_loss']:
        epochs_val = metrics['val_epochs'] if metrics['val_epochs'] else range(len(metrics['val_loss']))
        plt.plot(epochs_val, metrics['val_loss'], 'r-', linewidth=2, marker='s', 
                markersize=4, label='Validation Loss')
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Photometric Loss', fontsize=12)
    plt.title('Training vs Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'combined_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Combined loss plot saved to: {save_path}")


def plot_loss_per_iteration(metrics, output_dir, smooth_window=50):
    """Plot loss per iteration with optional smoothing"""
    if not metrics['loss_per_iter']:
        print("Warning: No iteration loss data available")
        return
    
    plt.figure(figsize=(12, 6))
    
    steps = metrics['iter_steps'] if metrics['iter_steps'] else range(len(metrics['loss_per_iter']))
    losses = metrics['loss_per_iter']
    
    # Plot raw data with low alpha
    plt.plot(steps, losses, 'b-', alpha=0.3, linewidth=0.5, label='Raw Loss')
    
    # Plot smoothed data
    if len(losses) > smooth_window:
        smoothed = np.convolve(losses, np.ones(smooth_window)/smooth_window, mode='valid')
        start_idx = (smooth_window - 1) // 2
        smoothed_steps = steps[start_idx:start_idx + len(smoothed)]
        plt.plot(smoothed_steps, smoothed, 'r-', linewidth=2, 
                label=f'Smoothed (window={smooth_window})')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Photometric Loss', fontsize=12)
    plt.title('Loss per Iteration', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'loss_per_iteration.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Loss per iteration plot saved to: {save_path}")


def plot_per_image_errors(per_image_errors, output_dir, top_n=20):
    """Plot bar chart of per-image errors"""
    if not per_image_errors:
        print("Warning: No per-image error data available")
        return
    
    # Sort by error and get top N worst/best
    sorted_errors = sorted(per_image_errors.items(), key=lambda x: x[1])
    
    if len(sorted_errors) > top_n:
        # Show best and worst
        best = sorted_errors[:top_n//2]
        worst = sorted_errors[-(top_n//2):]
        display_errors = best + worst
    else:
        display_errors = sorted_errors
    
    names = [x[0] for x in display_errors]
    errors = [x[1] for x in display_errors]
    
    plt.figure(figsize=(12, 6))
    colors = ['green' if e < np.median(errors) else 'red' for e in errors]
    bars = plt.bar(range(len(names)), errors, color=colors, alpha=0.7, edgecolor='black')
    plt.xticks(range(len(names)), names, rotation=45, ha='right', fontsize=8)
    plt.xlabel('Image', fontsize=12)
    plt.ylabel('Mean Corner Error (pixels)', fontsize=12)
    plt.title('Per-Image Corner Errors (Best & Worst)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'per_image_errors.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ Per-image errors plot saved to: {save_path}")


def count_parameters(model):
    """Count trainable and total parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def generate_model_summary(model, output_dir):
    """Generate model architecture summary"""
    print("\nGenerating model summary...")
    
    total_params, trainable_params = count_parameters(model)
    
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("Unsupervised HomographyNet Model Architecture Summary")
    summary_lines.append("=" * 70)
    summary_lines.append("")
    summary_lines.append(f"Total Parameters: {total_params:,}")
    summary_lines.append(f"Trainable Parameters: {trainable_params:,}")
    summary_lines.append(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    summary_lines.append("")
    summary_lines.append("-" * 70)
    summary_lines.append("Layer-by-Layer Breakdown:")
    summary_lines.append("-" * 70)
    
    for name, param in model.named_parameters():
        summary_lines.append(f"{name:50s} | Shape: {str(list(param.shape)):20s} | Params: {param.numel():,}")
    
    summary_lines.append("")
    summary_lines.append("=" * 70)
    summary_lines.append("Network Architecture (Forward Pass):")
    summary_lines.append("=" * 70)
    summary_lines.append("""
Unsupervised Homography Estimation Network

Input: Stacked patches (B, 128, 128, 6) - PA and PB concatenated depth-wise

Regression Network (similar to supervised):
  Conv Block 1: Conv2d(6, 64, 3) + BN + ReLU
  Conv Block 2: Conv2d(64, 64, 3) + BN + ReLU
  MaxPool2d(2) -> 64x64
  
  Conv Block 3: Conv2d(64, 64, 3) + BN + ReLU
  Conv Block 4: Conv2d(64, 64, 3) + BN + ReLU
  MaxPool2d(2) -> 32x32
  
  Conv Block 5: Conv2d(64, 128, 3) + BN + ReLU
  Conv Block 6: Conv2d(128, 128, 3) + BN + ReLU
  MaxPool2d(2) -> 16x16
  
  Conv Block 7: Conv2d(128, 128, 3) + BN + ReLU
  Conv Block 8: Conv2d(128, 128, 3) + BN + ReLU + Dropout(0.5)
  
  Flatten -> 128 * 16 * 16 = 32768
  FC1: Linear(32768, 1024) + ReLU + Dropout(0.5)
  FC2: Linear(1024, 8)

Output: H4Pt (B, 8) - 4 corner displacements (x, y) each

Loss: Photometric loss (L1 difference between warped PA and PB)
""")
    summary_lines.append("=" * 70)
    
    summary_text = "\n".join(summary_lines)
    
    # Save to file
    save_path = os.path.join(output_dir, 'model_summary.txt')
    with open(save_path, 'w') as f:
        f.write(summary_text)
    print(f"✓ Model summary saved to: {save_path}")
    
    return total_params, trainable_params


def generate_report(results, output_dir, model_name="Unsupervised", metrics=None, model=None):
    """Generate comprehensive report with visualizations"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    errors = results['errors']
    samples = results['samples']
    per_image_errors = results.get('per_image_errors', {})
    
    print("\n" + "="*70)
    print("STARTING REPORT GENERATION")
    print("="*70)
    
    # 0. Model Summary (if model provided)
    if model is not None:
        print("\n" + "-"*70)
        print("GENERATING MODEL SUMMARY")
        print("-"*70)
        total_params, trainable_params = generate_model_summary(model, output_dir)
    
    # 0b. Training Plots (if metrics provided)
    if metrics is not None:
        print("\n" + "-"*70)
        print("GENERATING TRAINING PLOTS")
        print("-"*70)
        plot_train_loss(metrics, output_dir)
        plot_val_loss(metrics, output_dir)
        plot_combined_loss(metrics, output_dir)
        plot_loss_per_iteration(metrics, output_dir)
    
    # 1. Statistics Report
    print("\n" + "-"*70)
    print("GENERATING TEST EVALUATION REPORTS")
    print("-"*70)
    print("\n" + "="*70)
    print("Generating Statistics Report...")
    print("="*70)
    
    stats_file = os.path.join(output_dir, 'statistics.txt')
    with open(stats_file, 'w') as f:
        f.write(f"{'='*70}\n")
        f.write(f"{model_name} Homography Model - Test Results\n")
        f.write(f"{'='*70}\n\n")
        
        f.write(f"Total Samples: {len(errors)}\n\n")
        
        f.write(f"Corner Error Statistics (pixels):\n")
        f.write(f"  Mean:       {errors.mean():.4f}\n")
        f.write(f"  Median:     {np.median(errors):.4f}\n")
        f.write(f"  Std Dev:    {errors.std():.4f}\n")
        f.write(f"  Min:        {errors.min():.4f}\n")
        f.write(f"  Max:        {errors.max():.4f}\n\n")
        
        f.write(f"Percentiles:\n")
        for p in [25, 50, 75, 90, 95, 99]:
            f.write(f"  {p}th:       {np.percentile(errors, p):.4f}\n")
        
        f.write(f"\nError Distribution:\n")
        f.write(f"  < 5 pixels:   {np.sum(errors < 5) / len(errors) * 100:.1f}%\n")
        f.write(f"  < 10 pixels:  {np.sum(errors < 10) / len(errors) * 100:.1f}%\n")
        f.write(f"  < 20 pixels:  {np.sum(errors < 20) / len(errors) * 100:.1f}%\n")
        f.write(f"  >= 20 pixels: {np.sum(errors >= 20) / len(errors) * 100:.1f}%\n")
        
        f.write(f"\n{'='*70}\n")
    
    print(f"✓ Statistics saved to: {stats_file}")
    
    # 2. Error Histogram
    print("\nGenerating Error Histogram...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(errors.mean(), color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {errors.mean():.2f}px')
    ax.axvline(np.median(errors), color='green', linestyle='--', linewidth=2,
               label=f'Median: {np.median(errors):.2f}px')
    ax.set_xlabel('Corner Error (pixels)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'{model_name} Model - Corner Error Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    hist_file = os.path.join(output_dir, 'error_histogram.png')
    plt.tight_layout()
    plt.savefig(hist_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Histogram saved to: {hist_file}")
    
    # 3. Sample Predictions Visualization
    print("\nGenerating Sample Predictions...")
    
    num_samples_to_show = min(6, len(samples))
    if num_samples_to_show == 0:
        print("⚠ No samples available for prediction visualization, skipping.")
    else:
        fig, axes = plt.subplots(num_samples_to_show, 3, figsize=(15, 5*num_samples_to_show))
    
        if num_samples_to_show == 1:
            axes = axes.reshape(1, -1)
        
        for idx in range(num_samples_to_show):
            sample = samples[idx]
            
            # PA (BGR -> RGB for display)
            PA_rgb = np.clip(sample['PA'][:, :, ::-1], 0, 1)
            axes[idx, 0].imshow(PA_rgb)
            axes[idx, 0].set_title(f'Sample {idx+1}: Patch A', fontsize=10)
            axes[idx, 0].axis('off')
            
            # Warped PA (BGR -> RGB for display)
            warped = np.clip(sample['warped_PA'][:, :, ::-1], 0, 1)
            axes[idx, 1].imshow(warped)
            axes[idx, 1].set_title(f'Warped PA (Predicted)', fontsize=10)
            axes[idx, 1].axis('off')
            
            # PB with error (BGR -> RGB for display)
            PB_rgb = np.clip(sample['PB'][:, :, ::-1], 0, 1)
            axes[idx, 2].imshow(PB_rgb)
            axes[idx, 2].set_title(f'Patch B (Target)\nError: {sample["error"]:.2f}px', fontsize=10)
            axes[idx, 2].axis('off')
        
        plt.suptitle(f'{model_name} Model - Sample Predictions', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        samples_file = os.path.join(output_dir, 'sample_predictions.png')
        plt.savefig(samples_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Sample predictions saved to: {samples_file}")
    
    # 4. Photometric Loss Visualization
    print("\nGenerating Photometric Loss Visualization...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx in range(min(3, len(samples))):
        sample = samples[idx]
        
        # Top row: Warped PA vs PB (BGR -> RGB)
        axes[0, idx].imshow(np.clip(sample['warped_PA'][:, :, ::-1], 0, 1))
        axes[0, idx].set_title(f'Warped PA {idx+1}', fontsize=10)
        axes[0, idx].axis('off')
        
        # Bottom row: Difference (photometric error)
        diff = np.abs(sample['warped_PA'] - sample['PB'])
        im = axes[1, idx].imshow(diff, cmap='hot')
        axes[1, idx].set_title(f'L1 Difference\nMean: {diff.mean():.4f}', fontsize=10)
        axes[1, idx].axis('off')
        plt.colorbar(im, ax=axes[1, idx], fraction=0.046, pad=0.04)
    
    plt.suptitle(f'{model_name} Model - Photometric Loss Visualization', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    photo_file = os.path.join(output_dir, 'photometric_loss.png')
    plt.savefig(photo_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Photometric loss visualization saved to: {photo_file}")
    
    # 5. Box Plot
    print("\nGenerating Box Plot...")
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    bp = ax.boxplot([errors], labels=[model_name], patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][0].set_edgecolor('black')
    ax.set_ylabel('Corner Error (pixels)', fontsize=12)
    ax.set_title('Error Distribution Box Plot', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    boxplot_file = os.path.join(output_dir, 'error_boxplot.png')
    plt.tight_layout()
    plt.savefig(boxplot_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Box plot saved to: {boxplot_file}")
    
    # 6. Per-Image Errors
    if per_image_errors:
        print("\nGenerating Per-Image Errors Plot...")
        plot_per_image_errors(per_image_errors, output_dir)
    
    print("\n" + "="*70)
    print("Report Generation Complete!")
    print("="*70)
    print(f"\nAll reports saved to: {output_dir}")
    print(f"\nFiles generated:")
    
    # List test evaluation files
    print(f"  Test Evaluation:")
    print(f"    - statistics.txt")
    print(f"    - error_histogram.png")
    print(f"    - sample_predictions.png")
    print(f"    - photometric_loss.png")
    print(f"    - error_boxplot.png")
    if per_image_errors:
        print(f"    - per_image_errors.png")
    
    # List training files if they exist
    if metrics is not None:
        print(f"  Training & Validation:")
        print(f"    - train_loss.png")
        print(f"    - val_loss.png")
        print(f"    - combined_loss.png")
        print(f"    - loss_per_iteration.png")
    
    # List model summary if it exists
    if model is not None:
        print(f"  Model Info:")
        print(f"    - model_summary.txt")
    
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Generate reports for unsupervised model')
    parser.add_argument(
        '--CheckPointPath',
        default='../Checkpoints_Unsup/140model.ckpt',
        help='Path to trained model checkpoint'
    )
    parser.add_argument(
        '--TestBasePath',
        default='../Data/Test/Phase2',
        help='Path to test images'
    )
    parser.add_argument(
        '--OutputPath',
        default='./Reports_Unsupervised',
        help='Path to save reports'
    )
    parser.add_argument(
        '--LogsPath',
        default='Logs_Unsup/',
        help='Path to TensorBoard logs directory'
    )
    parser.add_argument(
        '--PatchSize',
        type=int,
        nargs=2,
        default=[128, 128],
        help='Patch size used in training'
    )
    parser.add_argument(
        '--Rho',
        type=int,
        default=None,
        help='Max perturbation in pixels (default: patch_size//6, matching training)'
    )
    parser.add_argument(
        '--NumSamples',
        type=int,
        default=1000,
        help='Number of test samples'
    )
    parser.add_argument(
        '--SamplesPerImage',
        type=int,
        default=1,
        help='Number of samples per image for per-image error calculation'
    )
    parser.add_argument(
        '--SkipTrainingPlots',
        action='store_true',
        help='Skip training plot generation (only generate test reports)'
    )
    
    args = parser.parse_args()
    
    # Print header
    print("=" * 70)
    print("UNSUPERVISED HOMOGRAPHY MODEL - REPORT GENERATION")
    print("=" * 70)
    print(f"Model Path: {args.CheckPointPath}")
    print(f"Test Path: {args.TestBasePath}")
    print(f"Logs Path: {args.LogsPath}")
    print(f"Output Directory: {args.OutputPath}")
    print(f"Patch Size: {args.PatchSize}")
    print(f"Rho: {args.Rho} (will be computed from patch_size if None)")
    print(f"Num Samples: {args.NumSamples}")
    print("=" * 70 + "\n")
    
    # Compute rho to match training config if not explicitly provided
    patch_size = tuple(args.PatchSize)
    if args.Rho is None:
        rho = min(patch_size[0], patch_size[1]) // 6
        print(f"Rho not specified, using training default: {rho}px (patch_size//6)")
    else:
        rho = args.Rho
        print(f"Using user-specified Rho: {rho}px")
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Load model
    print("Loading model...")
    if not os.path.exists(args.CheckPointPath):
        print(f"ERROR: Model file not found at {args.CheckPointPath}")
        return
    
    model = load_unsupervised_model(args.CheckPointPath, device, patch_size=patch_size)
    print("✓ Model loaded successfully\n")
    
    # Load TensorBoard logs
    metrics = None
    if not args.SkipTrainingPlots and os.path.exists(args.LogsPath):
        metrics = load_tensorboard_logs(args.LogsPath)
        if metrics is None:
            print("Warning: Could not load training logs, skipping training plots")
    elif not os.path.exists(args.LogsPath):
        print(f"Warning: Logs path not found: {args.LogsPath}, skipping training plots")
    
    # Test
    results = test_on_samples(
        model, 
        args.TestBasePath,
        patch_size=patch_size,
        num_samples=args.NumSamples,
        rho=rho,
        device=device,
        samples_per_image=args.SamplesPerImage
    )
    
    if results is None:
        print("Error: No test results generated")
        return
    
    # Generate reports
    generate_report(
        results, 
        args.OutputPath, 
        model_name="Unsupervised",
        metrics=metrics,
        model=model
    )
    
    print(f"\n✓ All done! Check {args.OutputPath} for results.\n")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3

"""
Utility script to generate all required reports for Phase 2 (HomographyNet)
This script will generate:
1. Train Loss plot over Epochs
2. Validation Loss plot over Epochs
3. Combined Loss plot (Train + Val)
4. Loss per Iteration plot
5. Corner Error Histogram on Test Data
6. Per-Image Corner Error Bar Chart
7. Model Architecture visualization
8. Model parameter count
9. Sample Predictions Visualization

Usage:
    python GenerateReports.py --ModelPath ../Checkpoints/49model.ckpt --LogsPath Logs/
    python GenerateReports.py --ModelPath ../Checkpoints/49model.ckpt --LogsPath Logs/ --OutputDir ./Reports
"""

import torch
import cv2
import sys
import os
import numpy as np
import argparse
import glob
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator
from Network.Network import HomographyModel, Net
from Misc.DataUtils import generate_homography_pair, stack_patch_pair
from tqdm import tqdm

# Don't generate pyc codes
sys.dont_write_bytecode = True


def load_tensorboard_logs(logs_path):
    """
    Load training metrics from TensorBoard event files
    
    Args:
        logs_path: Path to TensorBoard logs directory
    
    Returns:
        dict with 'train_loss', 'val_loss', 'loss_per_iter' as lists
    """
    print("Loading TensorBoard logs...")
    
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
    
    # Extract metrics
    if 'LossPerEpoch/Train' in tags:
        events = ea.Scalars('LossPerEpoch/Train')
        metrics['train_loss'] = [e.value for e in events]
        metrics['train_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['train_loss'])} train loss values")
    
    if 'LossPerEpoch/Validation' in tags:
        events = ea.Scalars('LossPerEpoch/Validation')
        metrics['val_loss'] = [e.value for e in events]
        metrics['val_epochs'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['val_loss'])} validation loss values")
    
    if 'LossEveryIter' in tags:
        events = ea.Scalars('LossEveryIter')
        metrics['loss_per_iter'] = [e.value for e in events]
        metrics['iter_steps'] = [e.step for e in events]
        print(f"  Loaded {len(metrics['loss_per_iter'])} iteration loss values")
    
    return metrics


def plot_train_loss(metrics, output_dir):
    """Plot training loss over epochs"""
    if not metrics['train_loss']:
        print("Warning: No training loss data available")
        return
    
    plt.figure(figsize=(10, 6))
    epochs = metrics['train_epochs'] if metrics['train_epochs'] else range(len(metrics['train_loss']))
    plt.plot(epochs, metrics['train_loss'], 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Training Loss over Epochs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'train_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def plot_val_loss(metrics, output_dir):
    """Plot validation loss over epochs"""
    if not metrics['val_loss']:
        print("Warning: No validation loss data available")
        return
    
    plt.figure(figsize=(10, 6))
    epochs = metrics['val_epochs'] if metrics['val_epochs'] else range(len(metrics['val_loss']))
    plt.plot(epochs, metrics['val_loss'], 'r-', linewidth=2, marker='s', markersize=4)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Validation Loss over Epochs', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'val_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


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
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Training vs Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'combined_loss.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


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
        # mode='valid' output length = len(losses) - smooth_window + 1
        # Center the smoothed values by taking appropriate slice of steps
        start_idx = (smooth_window - 1) // 2
        smoothed_steps = steps[start_idx:start_idx + len(smoothed)]
        plt.plot(smoothed_steps, smoothed, 'r-', linewidth=2, 
                label=f'Smoothed (window={smooth_window})')
    
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Loss per Iteration', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'loss_per_iteration.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def compute_corner_error(pred_h4pt, gt_h4pt):
    """Compute mean corner error (Euclidean distance)"""
    pred_corners = pred_h4pt.reshape(4, 2)
    gt_corners = gt_h4pt.reshape(4, 2)
    errors = np.linalg.norm(pred_corners - gt_corners, axis=-1)
    return errors.mean(), errors


def evaluate_on_test_data(model, test_path, patch_size, rho, num_samples, device):
    """
    Evaluate model on test images and compute corner errors
    
    Returns:
        all_errors: List of all corner errors
        per_image_errors: Dict mapping image name to mean error
    """
    print("\nEvaluating on test data...")
    model.eval()
    MP, NP = patch_size
    
    # Get test images
    image_files = sorted(glob.glob(os.path.join(test_path, '*.jpg')))
    if not image_files:
        print(f"Warning: No test images found in {test_path}")
        return [], {}
    
    print(f"  Found {len(image_files)} test images")
    print(f"  Patch size: {MP}x{NP}, rho: {rho}, samples/image: {num_samples}")
    
    all_errors = []
    per_image_errors = {}
    
    with torch.no_grad():
        for img_path in tqdm(image_files, desc="Testing"):
            img_name = os.path.basename(img_path)
            IA = np.float32(cv2.imread(img_path))
            
            if IA is None:
                continue
            
            IA = IA / 255.0  # Normalize
            M, N = IA.shape[0], IA.shape[1]
            
            if M < MP + 2 * rho or N < NP + 2 * rho:
                continue
            
            image_errors = []
            for _ in range(num_samples):
                try:
                    PA, PB, H4Pt_gt = generate_homography_pair(
                        IA, patch_size=(MP, NP), rho=rho, max_translation=0
                    )
                    stacked = stack_patch_pair(PA, PB)
                    stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
                    H4Pt_pred = model(stacked_tensor).cpu().numpy()[0]
                    
                    mean_error, _ = compute_corner_error(H4Pt_pred, H4Pt_gt)
                    image_errors.append(mean_error)
                    all_errors.append(mean_error)
                except ValueError:
                    continue
            
            if image_errors:
                per_image_errors[img_name] = np.mean(image_errors)
    
    return all_errors, per_image_errors


def plot_corner_error_histogram(all_errors, output_dir):
    """Plot histogram of corner errors"""
    if not all_errors:
        print("Warning: No corner error data available")
        return
    
    mean_error = np.mean(all_errors)
    std_error = np.std(all_errors)
    
    plt.figure(figsize=(10, 6))
    plt.hist(all_errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    plt.axvline(mean_error, color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {mean_error:.2f}px')
    plt.axvline(mean_error + std_error, color='orange', linestyle=':', linewidth=2,
               label=f'+1 Std: {mean_error + std_error:.2f}px')
    plt.axvline(mean_error - std_error, color='orange', linestyle=':', linewidth=2,
               label=f'-1 Std: {mean_error - std_error:.2f}px')
    
    plt.xlabel('Corner Error (pixels)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Corner Errors on Test Set', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(output_dir, 'corner_error_histogram.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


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
    print(f"  Saved: {save_path}")


def visualize_sample_predictions(model, test_path, patch_size, rho, device, output_dir, num_samples=4):
    """Generate visualization of sample predictions"""
    print("\nGenerating sample prediction visualizations...")
    model.eval()
    MP, NP = patch_size
    
    image_files = sorted(glob.glob(os.path.join(test_path, '*.jpg')))
    if not image_files:
        return
    
    # Select random images
    selected = np.random.choice(image_files, min(num_samples, len(image_files)), replace=False)
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 4*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    with torch.no_grad():
        for idx, img_path in enumerate(selected):
            IA = np.float32(cv2.imread(img_path))
            if IA is None:
                continue
            
            IA = IA / 255.0
            M, N = IA.shape[0], IA.shape[1]
            
            if M < MP + 2 * rho or N < NP + 2 * rho:
                continue
            
            try:
                PA, PB, H4Pt_gt = generate_homography_pair(
                    IA, patch_size=(MP, NP), rho=rho, max_translation=0
                )
                stacked = stack_patch_pair(PA, PB)
                stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
                H4Pt_pred = model(stacked_tensor).cpu().numpy()[0]
                
                mean_error, corner_errors = compute_corner_error(H4Pt_pred, H4Pt_gt)
                
                # Convert for display
                PA_display = np.clip(PA * 255.0, 0, 255).astype(np.uint8)
                PB_display = np.clip(PB * 255.0, 0, 255).astype(np.uint8)
                
                # Define corners
                CA = np.array([[0, 0], [NP, 0], [0, MP], [NP, MP]], dtype=np.float32)
                CB_gt = CA + H4Pt_gt.reshape(4, 2)
                CB_pred = CA + H4Pt_pred.reshape(4, 2)
                
                # Plot PA
                axes[idx, 0].imshow(cv2.cvtColor(PA_display, cv2.COLOR_BGR2RGB))
                axes[idx, 0].set_title(f'Original Patch (PA)', fontsize=10)
                axes[idx, 0].axis('off')
                
                # Plot PB with GT corners
                axes[idx, 1].imshow(cv2.cvtColor(PB_display, cv2.COLOR_BGR2RGB))
                for i, (x, y) in enumerate(CB_gt):
                    axes[idx, 1].plot(x, y, 'bo', markersize=6)
                corner_order = [0, 1, 3, 2, 0]
                for i in range(len(corner_order) - 1):
                    p1, p2 = CB_gt[corner_order[i]], CB_gt[corner_order[i+1]]
                    axes[idx, 1].plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', linewidth=1.5)
                axes[idx, 1].set_title('Warped Patch (PB) + GT Corners', fontsize=10)
                axes[idx, 1].axis('off')
                
                # Plot PB with predicted corners
                axes[idx, 2].imshow(cv2.cvtColor(PB_display, cv2.COLOR_BGR2RGB))
                for i, (x, y) in enumerate(CB_pred):
                    axes[idx, 2].plot(x, y, 'ro', markersize=6)
                for i in range(len(corner_order) - 1):
                    p1, p2 = CB_pred[corner_order[i]], CB_pred[corner_order[i+1]]
                    axes[idx, 2].plot([p1[0], p2[0]], [p1[1], p2[1]], 'r-', linewidth=1.5)
                axes[idx, 2].set_title(f'Predicted Corners (Error: {mean_error:.2f}px)', fontsize=10)
                axes[idx, 2].axis('off')
                
            except ValueError:
                continue
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'sample_predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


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
    summary_lines.append("HomographyNet Model Architecture Summary")
    summary_lines.append("=" * 70)
    summary_lines.append("")
    summary_lines.append(f"Total Parameters: {total_params:,}")
    summary_lines.append(f"Trainable Parameters: {trainable_params:,}")
    summary_lines.append(f"Non-trainable Parameters: {total_params - trainable_params:,}")
    summary_lines.append("")
    summary_lines.append("-" * 70)
    summary_lines.append("Layer-by-Layer Breakdown:")
    summary_lines.append("-" * 70)
    
    # Get the inner Net model
    net = model.model if hasattr(model, 'model') else model
    
    for name, param in net.named_parameters():
        summary_lines.append(f"{name:40s} | Shape: {str(list(param.shape)):20s} | Params: {param.numel():,}")
    
    summary_lines.append("")
    summary_lines.append("=" * 70)
    summary_lines.append("Network Architecture (Forward Pass):")
    summary_lines.append("=" * 70)
    summary_lines.append("""
Input: Stacked patches (B, 128, 128, 6) - PA and PB concatenated depth-wise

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
""")
    summary_lines.append("=" * 70)
    
    summary_text = "\n".join(summary_lines)
    
    # Save to file
    save_path = os.path.join(output_dir, 'model_summary.txt')
    with open(save_path, 'w') as f:
        f.write(summary_text)
    print(f"  Saved: {save_path}")
    
    # Also print to console
    print(summary_text)
    
    return total_params, trainable_params


def save_test_statistics(all_errors, per_image_errors, output_dir):
    """Save test statistics to file"""
    if not all_errors:
        return
    
    stats_lines = []
    stats_lines.append("=" * 70)
    stats_lines.append("Phase 2 Test Statistics")
    stats_lines.append("=" * 70)
    stats_lines.append("")
    stats_lines.append(f"Total samples tested: {len(all_errors)}")
    stats_lines.append(f"Mean corner error: {np.mean(all_errors):.4f} pixels")
    stats_lines.append(f"Std corner error: {np.std(all_errors):.4f} pixels")
    stats_lines.append(f"Min corner error: {np.min(all_errors):.4f} pixels")
    stats_lines.append(f"Max corner error: {np.max(all_errors):.4f} pixels")
    stats_lines.append(f"Median corner error: {np.median(all_errors):.4f} pixels")
    stats_lines.append("")
    stats_lines.append("Percentiles:")
    for p in [25, 50, 75, 90, 95, 99]:
        stats_lines.append(f"  {p}th percentile: {np.percentile(all_errors, p):.4f} pixels")
    stats_lines.append("")
    stats_lines.append("=" * 70)
    
    if per_image_errors:
        stats_lines.append("")
        stats_lines.append("Per-Image Results (sorted by error):")
        stats_lines.append("-" * 70)
        for img_name, error in sorted(per_image_errors.items(), key=lambda x: x[1]):
            stats_lines.append(f"  {img_name}: {error:.4f} pixels")
    
    save_path = os.path.join(output_dir, 'test_statistics.txt')
    with open(save_path, 'w') as f:
        f.write("\n".join(stats_lines))
    print(f"  Saved: {save_path}")


def main():
    Parser = argparse.ArgumentParser(description='Phase 2 Report Generation Utility')
    Parser.add_argument(
        '--ModelPath',
        default='../Checkpoints/149model.ckpt',
        help='Path to trained model checkpoint'
    )
    Parser.add_argument(
        '--LogsPath',
        default='Logs/',
        help='Path to TensorBoard logs directory'
    )
    Parser.add_argument(
        '--TestPath',
        default='../Data/Test/Phase2',
        help='Path to test images directory'
    )
    Parser.add_argument(
        '--OutputDir',
        default='./Reports',
        help='Directory to save generated reports'
    )
    Parser.add_argument(
        '--PatchSize',
        type=int,
        nargs=2,
        default=[128, 128],
        help='Patch size (MP NP) used in training, Default: 128 128'
    )
    Parser.add_argument(
        '--Rho',
        type=int,
        default=32,
        help='Max perturbation in pixels, Default: 32'
    )
    Parser.add_argument(
        '--NumSamples',
        type=int,
        default=10,
        help='Number of random samples per test image, Default: 10'
    )
    Parser.add_argument(
        '--SkipTest',
        action='store_true',
        help='Skip test evaluation (only generate plots from logs)'
    )
    
    Args = Parser.parse_args()
    
    # Create output directory
    os.makedirs(Args.OutputDir, exist_ok=True)
    
    print("=" * 70)
    print("PHASE 2 REPORT GENERATION UTILITY")
    print("=" * 70)
    print(f"Model Path: {Args.ModelPath}")
    print(f"Logs Path: {Args.LogsPath}")
    print(f"Test Path: {Args.TestPath}")
    print(f"Output Directory: {Args.OutputDir}")
    print(f"Patch Size: {Args.PatchSize}")
    print(f"Rho: {Args.Rho}")
    print("=" * 70 + "\n")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # Load model
    print("Loading model...")
    if not os.path.exists(Args.ModelPath):
        print(f"ERROR: Model file not found at {Args.ModelPath}")
        print("Please provide a valid model checkpoint path.")
        return
    
    model = HomographyModel().to(device)
    checkpoint = torch.load(Args.ModelPath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Model loaded successfully!")
    if 'epoch' in checkpoint:
        print(f"  Checkpoint epoch: {checkpoint['epoch']}")
    print()
    
    # Generate model summary
    print("-" * 70)
    print("GENERATING MODEL SUMMARY")
    print("-" * 70)
    total_params, trainable_params = generate_model_summary(model, Args.OutputDir)
    
    # Load TensorBoard logs and generate plots
    print("\n" + "-" * 70)
    print("GENERATING TRAINING PLOTS")
    print("-" * 70)
    metrics = load_tensorboard_logs(Args.LogsPath)
    
    if metrics:
        print("\nGenerating loss plots...")
        plot_train_loss(metrics, Args.OutputDir)
        plot_val_loss(metrics, Args.OutputDir)
        plot_combined_loss(metrics, Args.OutputDir)
        plot_loss_per_iteration(metrics, Args.OutputDir)
    else:
        print("Warning: Could not load TensorBoard logs, skipping training plots")
    
    # Evaluate on test data
    if not Args.SkipTest:
        print("\n" + "-" * 70)
        print("GENERATING TEST EVALUATION REPORTS")
        print("-" * 70)
        
        if os.path.exists(Args.TestPath):
            patch_size = tuple(Args.PatchSize)
            all_errors, per_image_errors = evaluate_on_test_data(
                model, Args.TestPath, patch_size, Args.Rho, Args.NumSamples, device
            )
            
            if all_errors:
                print("\nGenerating test result plots...")
                plot_corner_error_histogram(all_errors, Args.OutputDir)
                plot_per_image_errors(per_image_errors, Args.OutputDir)
                visualize_sample_predictions(model, Args.TestPath, patch_size, 
                                           Args.Rho, device, Args.OutputDir)
                save_test_statistics(all_errors, per_image_errors, Args.OutputDir)
        else:
            print(f"Warning: Test path not found: {Args.TestPath}")
    
    # Final summary
    print("\n" + "=" * 70)
    print("REPORT GENERATION COMPLETE!")
    print("=" * 70)
    print(f"\nAll reports saved to: {Args.OutputDir}")
    print("\nGenerated files:")
    print("  Training & Validation:")
    print("    - train_loss.png")
    print("    - val_loss.png")
    print("    - combined_loss.png")
    print("    - loss_per_iteration.png")
    print("  Test Evaluation:")
    print("    - corner_error_histogram.png")
    print("    - per_image_errors.png")
    print("    - sample_predictions.png")
    print("    - test_statistics.txt")
    print("  Model Info:")
    print("    - model_summary.txt")
    print(f"\nModel Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print("=" * 70)


if __name__ == '__main__':
    main()

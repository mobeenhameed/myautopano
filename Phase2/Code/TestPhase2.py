#!/usr/bin/env python
"""
RBE/CS549: Phase 2 Testing Script
Tests the trained HomographyNet on Phase2 test images to evaluate generalization (corner error)

Author(s):
Modified from starter code
"""

import torch
import cv2
import sys
import os
import numpy as np
import argparse
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
from Network.Network import HomographyModel
from Misc.DataUtils import generate_homography_pair, stack_patch_pair

# Don't generate pyc codes
sys.dont_write_bytecode = True


def load_model(checkpoint_path, device, model_type='Sup'):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to .ckpt file
        device: torch device (cuda/cpu)
        model_type: 'Sup' for supervised, 'Unsup' for unsupervised
    
    Returns:
        model: Loaded HomographyModel or regression network from UnsupervisedHomographyModel
        is_unsupervised: Boolean indicating if model is unsupervised
    """
    from Network.Network import UnsupervisedHomographyModel
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if model_type == 'Unsup':
        # Load unsupervised model
        full_model = UnsupervisedHomographyModel().to(device)
        full_model.load_state_dict(checkpoint['model_state_dict'])
        # For testing, we only need the regression network part
        model = full_model.regression_net
        is_unsupervised = True
        print(f"Loaded UNSUPERVISED model from {checkpoint_path}")
    else:
        # Load supervised model
        model = HomographyModel().to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        is_unsupervised = False
        print(f"Loaded SUPERVISED model from {checkpoint_path}")
    
    model.eval()
    return model, is_unsupervised


def compute_corner_error(pred_h4pt, gt_h4pt):
    """
    Compute mean corner error (Euclidean distance) between predicted and GT
    
    Args:
        pred_h4pt: Predicted H4Pt (8,) or (B, 8)
        gt_h4pt: Ground truth H4Pt (8,) or (B, 8)
    
    Returns:
        mean_error: Mean corner error in pixels
    """
    if len(pred_h4pt.shape) == 1:
        pred_h4pt = pred_h4pt.reshape(4, 2)
        gt_h4pt = gt_h4pt.reshape(4, 2)
    else:
        pred_h4pt = pred_h4pt.reshape(-1, 4, 2)
        gt_h4pt = gt_h4pt.reshape(-1, 4, 2)
    
    # Euclidean distance per corner
    errors = np.linalg.norm(pred_h4pt - gt_h4pt, axis=-1)
    return errors.mean()


def test_generalization(model, test_images_dir, patch_size=(32, 32), 
                       num_samples_per_image=10, rho=8, device='cuda'):
    """
    Test model generalization on Phase2 test images
    Apply random perturbations and measure corner error
    
    Args:
        model: Trained HomographyModel
        test_images_dir: Directory with test images
        patch_size: (MP, NP) patch size used in training
        num_samples_per_image: Number of random crops per image
        rho: Max perturbation in pixels
        device: torch device
    
    Returns:
        mean_error: Mean corner error across all samples
        results: List of (image_name, error) tuples
    """
    model.eval()
    MP, NP = patch_size
    
    # Get all test images
    image_files = sorted(glob.glob(os.path.join(test_images_dir, '*.jpg')))
    print(f"\nTesting generalization on {len(image_files)} images...")
    print(f"Patch size: {MP}x{NP}, rho: {rho}, samples per image: {num_samples_per_image}")
    
    all_errors = []
    results = []
    
    with torch.no_grad():
        for img_path in tqdm(image_files, desc="Testing images"):
            img_name = os.path.basename(img_path)
            IA = np.float32(cv2.imread(img_path))
            
            if IA is None:
                print(f"Warning: Could not read {img_path}")
                continue
            
            # Normalize to [0, 1] - must match training normalization
            IA = IA / 255.0
            
            M, N = IA.shape[0], IA.shape[1]
            if M < MP + 2 * rho or N < NP + 2 * rho:
                print(f"Warning: Image {img_name} too small, skipping")
                continue
            
            image_errors = []
            
            # Generate multiple random samples per image
            for _ in range(num_samples_per_image):
                try:
                    # Generate synthetic pair with known H4Pt
                    PA, PB, H4Pt_gt = generate_homography_pair(
                        IA, patch_size=(MP, NP), rho=rho, max_translation=0
                    )
                    
                    # Stack patches and predict
                    stacked = stack_patch_pair(PA, PB)
                    stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
                    
                    # Predict H4Pt
                    H4Pt_pred = model(stacked_tensor).cpu().numpy()[0]
                    
                    # Compute corner error
                    error = compute_corner_error(H4Pt_pred, H4Pt_gt)
                    image_errors.append(error)
                    all_errors.append(error)
                    
                except ValueError:
                    continue
            
            if len(image_errors) > 0:
                mean_img_error = np.mean(image_errors)
                results.append((img_name, mean_img_error))
    
    mean_error = np.mean(all_errors) if len(all_errors) > 0 else float('inf')
    std_error = np.std(all_errors) if len(all_errors) > 0 else 0
    
    print(f"\n{'='*60}")
    print(f"Generalization Test Results")
    print(f"{'='*60}")
    print(f"Total samples: {len(all_errors)}")
    print(f"Mean corner error: {mean_error:.4f} pixels")
    print(f"Std corner error: {std_error:.4f} pixels")
    print(f"{'='*60}\n")
    
    return mean_error, results, all_errors


def save_results(output_file, mean_error, results, all_errors):
    """
    Save test results to file and plot histogram
    
    Args:
        output_file: Path to save results
        mean_error: Mean corner error
        results: List of (image_name, error) tuples
        all_errors: List of all errors
    """
    # Save text results
    with open(output_file, 'w') as f:
        f.write(f"Phase 2 Generalization Test Results\n")
        f.write(f"{'='*60}\n")
        f.write(f"Total samples: {len(all_errors)}\n")
        f.write(f"Mean corner error: {mean_error:.4f} pixels\n")
        f.write(f"Std corner error: {np.std(all_errors):.4f} pixels\n")
        f.write(f"Min corner error: {np.min(all_errors):.4f} pixels\n")
        f.write(f"Max corner error: {np.max(all_errors):.4f} pixels\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"Per-image results:\n")
        f.write(f"{'='*60}\n")
        for img_name, error in sorted(results, key=lambda x: x[1]):
            f.write(f"{img_name}: {error:.4f} pixels\n")
    
    print(f"Results saved to: {output_file}")
    
    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(all_errors, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(mean_error, color='r', linestyle='--', linewidth=2, label=f'Mean: {mean_error:.2f}px')
    plt.xlabel('Corner Error (pixels)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Corner Errors on Phase2 Test Set')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot_file = output_file.replace('.txt', '_histogram.png')
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Histogram saved to: {plot_file}")


def main():
    Parser = argparse.ArgumentParser(description='Phase 2 Testing Script')
    Parser.add_argument(
        '--CheckPointPath',
        default=None,
        help='Path to trained model checkpoint, Default: auto-select based on ModelType'
    )
    Parser.add_argument(
        '--TestBasePath',
        default='../Data/Test',
        help='Base path to test data'
    )
    Parser.add_argument(
        '--OutputPath',
        default=None,
        help='Path to save test results, Default: auto-select based on ModelType'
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
        default=8,
        help='Max perturbation in pixels, Default: 8'
    )
    Parser.add_argument(
        '--NumSamples',
        type=int,
        default=10,
        help='Number of random samples per test image, Default: 10'
    )
    Parser.add_argument(
        '--TestGeneralization',
        type=int,
        default=1,
        help='Test generalization on Phase2 images? 1=Yes, 0=No, Default: 1'
    )
    Parser.add_argument(
        '--ModelType',
        default='Sup',
        help='Model type: Sup (supervised) or Unsup (unsupervised), Default: Sup'
    )
    
    Args = Parser.parse_args()
    
    # Set default checkpoint path based on model type if not specified
    if Args.CheckPointPath is None:
        if Args.ModelType == 'Unsup':
            Args.CheckPointPath = '../Checkpoints_Unsup/49model.ckpt'
        else:
            Args.CheckPointPath = '../Checkpoints/49model.ckpt'
    
    # Set default output path based on model type if not specified
    if Args.OutputPath is None:
        if Args.ModelType == 'Unsup':
            Args.OutputPath = './TestResults_Unsup'
        else:
            Args.OutputPath = './TestResults'
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(Args.OutputPath, exist_ok=True)
    
    # Load model
    if not os.path.exists(Args.CheckPointPath):
        print(f"Error: Checkpoint not found: {Args.CheckPointPath}")
        return
    
    model, is_unsupervised = load_model(Args.CheckPointPath, device, Args.ModelType)
    patch_size = tuple(Args.PatchSize)
    
    # Test generalization on Phase2 images
    if Args.TestGeneralization:
        phase2_dir = os.path.join(Args.TestBasePath, 'Phase2')
        if os.path.exists(phase2_dir):
            mean_error, results, all_errors = test_generalization(
                model, phase2_dir, patch_size, Args.NumSamples, Args.Rho, device
            )
            
            # Save results
            results_file = os.path.join(Args.OutputPath, 'generalization_results.txt')
            save_results(results_file, mean_error, results, all_errors)
        else:
            print(f"Warning: Phase2 test directory not found: {phase2_dir}")
    
    print(f"\n{'='*60}")
    print(f"Testing complete! Results saved to: {Args.OutputPath}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

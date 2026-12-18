#!/usr/bin/env python

"""
Generate a static validation dataset for HomographyNet.

This script pre-generates validation patch pairs with known homographies
so that validation loss can be consistently compared across epochs.

Author: Auto-generated for CS549-P1 Phase2
"""

import os
import sys
import cv2
import numpy as np
import argparse
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Misc.DataUtils import generate_homography_pair, stack_patch_pair, ReadDirNames


def generate_validation_dataset(
    base_path,
    val_dir_names_file,
    output_dir,
    num_samples_per_image=1,
    patch_size=(128, 128),
    rho=32,
    seed=42
):
    """
    Generate a static validation dataset.
    
    Args:
        base_path: Path to the Data folder containing Val/ subfolder
        val_dir_names_file: Path to DirNamesVal.txt
        output_dir: Directory to save the generated dataset
        num_samples_per_image: Number of patch pairs to generate per validation image
        patch_size: Size of patches (height, width)
        rho: Maximum corner perturbation in pixels
        seed: Random seed for reproducibility
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Read validation image names
    val_dir_names = ReadDirNames(val_dir_names_file)
    print(f"Found {len(val_dir_names)} validation images")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    patches_dir = os.path.join(output_dir, "patches")
    os.makedirs(patches_dir, exist_ok=True)
    
    all_patches = []
    all_labels = []
    sample_idx = 0
    skipped = 0
    
    MP, NP = patch_size
    
    print(f"\nGenerating validation dataset...")
    print(f"  Patch size: {patch_size}")
    print(f"  Rho (max perturbation): {rho}")
    print(f"  Samples per image: {num_samples_per_image}")
    print(f"  Expected total samples: {len(val_dir_names) * num_samples_per_image}")
    print()
    
    for img_name in tqdm(val_dir_names, desc="Processing validation images"):
        img_path = os.path.join(base_path, img_name + ".jpg")
        
        # Load image
        IA = cv2.imread(img_path)
        if IA is None:
            print(f"Warning: Could not load {img_path}")
            skipped += 1
            continue
        
        IA = IA.astype(np.float32) / 255.0
        M, N = IA.shape[0], IA.shape[1]
        
        # Check if image is large enough
        if M < MP + 2 * rho or N < NP + 2 * rho:
            skipped += 1
            continue
        
        # Generate samples from this image
        for _ in range(num_samples_per_image):
            try:
                PA, PB, H4Pt = generate_homography_pair(
                    IA, patch_size=patch_size, rho=rho, max_translation=0
                )
                stacked = stack_patch_pair(PA, PB)
                
                all_patches.append(stacked)
                all_labels.append(H4Pt)
                sample_idx += 1
                
            except ValueError as e:
                # Image too small or other issue
                continue
    
    # Convert to numpy arrays
    all_patches = np.array(all_patches, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.float32)
    
    # Save as single numpy files for fast loading
    patches_file = os.path.join(output_dir, "val_patches.npy")
    labels_file = os.path.join(output_dir, "val_labels.npy")
    
    np.save(patches_file, all_patches)
    np.save(labels_file, all_labels)
    
    # Save metadata
    metadata_file = os.path.join(output_dir, "val_metadata.txt")
    with open(metadata_file, 'w') as f:
        f.write(f"Validation Dataset Metadata\n")
        f.write(f"{'='*50}\n")
        f.write(f"Total samples: {len(all_patches)}\n")
        f.write(f"Patch size: {patch_size}\n")
        f.write(f"Rho (max perturbation): {rho}\n")
        f.write(f"Random seed: {seed}\n")
        f.write(f"Samples per image: {num_samples_per_image}\n")
        f.write(f"Images skipped: {skipped}\n")
        f.write(f"Patches shape: {all_patches.shape}\n")
        f.write(f"Labels shape: {all_labels.shape}\n")
        f.write(f"Patches file size: {os.path.getsize(patches_file) / 1024 / 1024:.2f} MB\n")
        f.write(f"Labels file size: {os.path.getsize(labels_file) / 1024:.2f} KB\n")
    
    print(f"\n{'='*50}")
    print(f"Validation dataset generated successfully!")
    print(f"{'='*50}")
    print(f"Total samples: {len(all_patches)}")
    print(f"Images skipped (too small): {skipped}")
    print(f"Patches shape: {all_patches.shape}")
    print(f"Labels shape: {all_labels.shape}")
    print(f"\nSaved to: {output_dir}")
    print(f"  - val_patches.npy ({os.path.getsize(patches_file) / 1024 / 1024:.2f} MB)")
    print(f"  - val_labels.npy ({os.path.getsize(labels_file) / 1024:.2f} KB)")
    print(f"  - val_metadata.txt")
    print(f"{'='*50}")
    
    return all_patches, all_labels


def main():
    parser = argparse.ArgumentParser(description="Generate static validation dataset for HomographyNet")
    
    parser.add_argument(
        "--BasePath",
        default="Phase2/Data",
        help="Base path to Data folder containing Val/ subfolder"
    )
    parser.add_argument(
        "--ValDirNamesFile",
        default="./TxtFiles/DirNamesVal.txt",
        help="Path to DirNamesVal.txt"
    )
    parser.add_argument(
        "--OutputDir",
        default="./ValDataset",
        help="Output directory for generated dataset"
    )
    parser.add_argument(
        "--NumSamplesPerImage",
        type=int,
        default=1,
        help="Number of patch pairs to generate per validation image (default: 1)"
    )
    parser.add_argument(
        "--PatchSize",
        type=int,
        default=128,
        help="Patch size (square patches, default: 128)"
    )
    parser.add_argument(
        "--Rho",
        type=int,
        default=32,
        help="Maximum corner perturbation in pixels (default: 32)"
    )
    parser.add_argument(
        "--Seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    
    args = parser.parse_args()
    
    generate_validation_dataset(
        base_path=args.BasePath,
        val_dir_names_file=args.ValDirNamesFile,
        output_dir=args.OutputDir,
        num_samples_per_image=args.NumSamplesPerImage,
        patch_size=(args.PatchSize, args.PatchSize),
        rho=args.Rho,
        seed=args.Seed
    )


if __name__ == "__main__":
    main()

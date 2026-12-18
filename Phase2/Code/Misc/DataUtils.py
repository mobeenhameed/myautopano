"""
CMSC733 Spring 2019: Classical and Deep Learning Approaches for
Geometric Computer Vision
Homework 0: Alohomora: Phase 2 Starter Code


Author(s):
Nitin J. Sanket (nitinsan@terpmail.umd.edu)
PhD Candidate in Computer Science,
University of Maryland, College Park
"""

import os
import cv2
import numpy as np
import random
import skimage
import PIL
import sys

# Don't generate pyc codes
sys.dont_write_bytecode = True


# ---------------------------------------------------------------------------
# HomographyNet data generation: synthetic image pairs with known H4Pt
#
# Overview:
#   We need pairs (PA, PB) with known homography. We warp the full image so
#   that no black pixels or masking is needed.
#   Step 1: Pick patch PA from image IA with top-left in "active region" so
#           that after any corner perturbation in [-rho, rho], the quad stays inside IA.
#   Step 2: Perturb the 4 corners of PA by random amounts in [-rho, rho] to get CB.
#           H_AB = getPerspectiveTransform(CA, CB), H_BA = inv(H_AB).
#   Step 3: IB = warpPerspective(IA, H_BA); PB = IB at same rectangle as PA.
#   Label: H4Pt = CB - CA (8 values). Input to network: stack(PA, PB) depth-wise.
# ---------------------------------------------------------------------------

def get_active_region_bounds(M, N, patch_height, patch_width, rho):
    """
    Compute the region where the top-left corner of the patch can lie so that
    after any perturbation in [-rho, rho] to the 4 corners, the perturbed
    quadrilateral still lies entirely within the image.

    Image is M (height) x N (width). Patch is patch_height x patch_width.
    Returns (x_min, x_max, y_min, y_max) in pixel coordinates (x=col, y=row).
    """
    x_min = rho
    x_max = N - patch_width - rho
    y_min = rho
    y_max = M - patch_height - rho
    return x_min, x_max, y_min, y_max


def generate_homography_pair(IA, patch_size=(128, 128), rho=32, max_translation=0, return_debug=False):
    """
    Generate a synthetic image pair (PA, PB) with known 4-point homography label H4Pt.

    Step 1: Pick a random patch PA from IA such that after warping with max
            perturbation rho, all pixels stay inside the image (active region).
    Step 2: Perturb the 4 corners of PA by random amounts in [-rho, rho] to get
            corners CB. Optionally add a fixed translation to all 4 points.
            Compute H_AB (CA -> CB) and H_BA = inv(H_AB).
    Step 3: Warp IA with H_BA to get IB; extract patch PB at the same rectangle
            as PA. Label is H4Pt = CB - CA (8 values: 4 corners x 2 coords).

    Inputs:
        IA       : Image as numpy array (M x N x C), float32 or uint8
        patch_size : (MP, NP) patch height and width
        rho      : Maximum corner perturbation in pixels
        max_translation : Max random translation (tx, ty) added to all corners (0 to disable)

    Outputs:
        PA   : Patch from original image (MP x NP x C)
        PB   : Patch from warped image (MP x NP x C)
        H4Pt : 8-D label, (CB - CA).flatten() for the 4 corners
    """
    MP, NP = patch_size
    if IA.dtype != np.float32:
        IA = np.float32(IA)
    M, N = IA.shape[0], IA.shape[1]

    x_min, x_max, y_min, y_max = get_active_region_bounds(M, N, MP, NP, rho)
    if x_max < x_min or y_max < y_min:
        raise ValueError("Image too small for patch size and rho. Need M > MP+2*rho, N > NP+2*rho.")

    # Step 1: Random top-left corner in active region
    x = random.randint(int(x_min), int(x_max))
    y = random.randint(int(y_min), int(y_max))

    # Four corners of patch PA (in image coords: [x,y] = col, row)
    # Order: top-left, top-right, bottom-left, bottom-right (OpenCV convention)
    CA = np.array([
        [x, y],
        [x + NP, y],
        [x, y + MP],
        [x + NP, y + MP],
    ], dtype=np.float32)

    # Step 2: Random perturbation in [-rho, rho] for each corner
    perturbation = np.random.uniform(-rho, rho, (4, 2)).astype(np.float32)
    CB = CA + perturbation
    tx, ty = 0.0, 0.0

    # Optional: add a fixed translation for all 4 points (keeps network robust to translation)
    if max_translation > 0:
        tx = random.uniform(-max_translation, max_translation)
        ty = random.uniform(-max_translation, max_translation)
        CB = CB + np.array([tx, ty], dtype=np.float32)
        # Clip CB to image bounds so we don't sample outside
        CB[:, 0] = np.clip(CB[:, 0], 0, N - 1e-4)
        CB[:, 1] = np.clip(CB[:, 1], 0, M - 1e-4)

    # Homography from CA to CB; we warp image with H_BA so that rectangle CA in
    # warped image is filled from quadrilateral CB in original image
    H_AB = cv2.getPerspectiveTransform(CA, CB)
    H_BA = np.linalg.inv(H_AB)

    # Step 3: Warp full image with H_BA
    IB = cv2.warpPerspective(IA, H_BA, (N, M))

    # Extract patches: PA from IA, PB from IB using same rectangle (corners CA)
    PA = IA[y : y + MP, x : x + NP].copy()
    PB = IB[y : y + MP, x : x + NP].copy()

    # Label: H4Pt = CB - CA (4-point displacement), flatten to 8 values
    H4Pt = (CB - CA).flatten()

    if return_debug:
        corner_names = ["top-left", "top-right", "bottom-left", "bottom-right"]
        debug = {
            "image_shape": (M, N, IA.shape[2] if IA.ndim == 3 else 1),
            "patch_size": (MP, NP),
            "rho": rho,
            "active_region": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
            "top_left": (x, y),
            "CA": CA.copy(),
            "CB": CB.copy(),
            "perturbation": perturbation.copy(),
            "translation": (tx, ty),
            "H4Pt": H4Pt.copy(),
            "H4Pt_per_corner": [(corner_names[i], (CB[i] - CA[i]).tolist()) for i in range(4)],
            # Flat keys for easy logging in notebooks
            "M": M, "N": N, "MP": MP, "NP": NP,
            "x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max,
            "x": x, "y": y,
        }
        return PA, PB, H4Pt, debug
    return PA, PB, H4Pt


def stack_patch_pair(PA, PB):
    """
    Stack patches PA and PB depth-wise to form network input.
    Input shape: (MP, NP, 2*C) e.g. (128, 128, 6) for RGB.
    """
    return np.concatenate([PA, PB], axis=-1)


def SetupAll(BasePath, CheckPointPath):
    """
    Inputs:
    BasePath is the base path where Images are saved without "/" at the end
    CheckPointPath - Path to save checkpoints/model
    Outputs:
    DirNamesTrain - Variable with Subfolder paths to train files
    DirNamesVal - Variable with Subfolder paths to validation files
    SaveCheckPoint - Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    ImageSize - Size of the image
    NumTrainSamples - length(Train)
    NumValSamples - length(Val)
    NumTestRunsPerEpoch - Number of passes of Val data with MiniBatchSize
    Trainabels - Labels corresponding to Train
    NumClasses - Number of classes
    """
    # Setup DirNames
    DirNamesTrain = SetupDirNames(BasePath)
    DirNamesVal = ReadDirNames("./TxtFiles/DirNamesVal.txt")

    # Read and Setup Labels
    LabelsPathTrain = './TxtFiles/LabelsTrain.txt'
    TrainLabels = ReadLabels(LabelsPathTrain)

    # If CheckPointPath doesn't exist make the path
    if not (os.path.isdir(CheckPointPath)):
        os.makedirs(CheckPointPath)

    # Save checkpoint every SaveCheckPoint iteration in every epoch, checkpoint saved automatically after every epoch
    SaveCheckPoint = 100
    # Number of passes of Val data with MiniBatchSize
    NumTestRunsPerEpoch = 5

    # Image Input Shape
    ImageSize = [128, 128, 3]
    NumTrainSamples = len(DirNamesTrain)
    NumValSamples = len(DirNamesVal)

    # Number of classes
    NumClasses = 10

    return (
        DirNamesTrain,
        DirNamesVal,
        SaveCheckPoint,
        ImageSize,
        NumTrainSamples,
        NumValSamples,
        TrainLabels,
        NumClasses,
    )


def ReadLabels(LabelsPathTrain):
    if not (os.path.isfile(LabelsPathTrain)):
        print("ERROR: Train Labels do not exist in " + LabelsPathTrain)
        sys.exit()
    else:
        TrainLabels = open(LabelsPathTrain, "r")
        TrainLabels = TrainLabels.read()
        TrainLabels = list(map(float, TrainLabels.split()))

    return TrainLabels


def SetupDirNames(BasePath):
    """
    Inputs:
    BasePath is the base path where Images are saved without "/" at the end
    Outputs:
    Writes a file ./TxtFiles/DirNames.txt with full path to all image files without extension
    """
    DirNamesTrain = ReadDirNames("./TxtFiles/DirNamesTrain.txt")

    return DirNamesTrain


def ReadDirNames(ReadPath):
    """
    Inputs:
    ReadPath is the path of the file you want to read
    Outputs:
    DirNames is the data loaded from ./TxtFiles/DirNames.txt which has full path to all image files without extension
    """
    # Read text files
    DirNames = open(ReadPath, "r")
    DirNames = DirNames.read()
    DirNames = DirNames.split()
    return DirNames


# ---------------------------------------------------------------------------
# Static Validation Dataset Loading
# ---------------------------------------------------------------------------

def load_static_val_dataset(val_dataset_path):
    """
    Load pre-generated static validation dataset.
    
    Args:
        val_dataset_path: Path to directory containing val_patches.npy and val_labels.npy
    
    Returns:
        val_patches: numpy array of shape (N, H, W, C) - stacked patch pairs
        val_labels: numpy array of shape (N, 8) - H4Pt labels
    """
    patches_file = os.path.join(val_dataset_path, "val_patches.npy")
    labels_file = os.path.join(val_dataset_path, "val_labels.npy")
    
    if not os.path.exists(patches_file) or not os.path.exists(labels_file):
        raise FileNotFoundError(
            f"Static validation dataset not found at {val_dataset_path}. "
            f"Please run GenerateValDataset.py first to create it."
        )
    
    val_patches = np.load(patches_file)
    val_labels = np.load(labels_file)
    
    print(f"Loaded static validation dataset:")
    print(f"  Patches shape: {val_patches.shape}")
    print(f"  Labels shape: {val_labels.shape}")
    
    return val_patches, val_labels


def get_val_batch(val_patches, val_labels, batch_indices):
    """
    Get a batch of validation samples by indices.
    
    Args:
        val_patches: Full validation patches array
        val_labels: Full validation labels array
        batch_indices: List/array of indices to sample
    
    Returns:
        patches_batch: Batch of patches
        labels_batch: Batch of labels
    """
    return val_patches[batch_indices], val_labels[batch_indices]

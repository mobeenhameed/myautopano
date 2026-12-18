#!/usr/bin/evn python

"""
RBE/CS Fall 2022: Classical and Deep Learning Approaches for
Geometric Computer Vision
Project 1: MyAutoPano: Phase 2 Starter Code


Author(s):
Lening Li (lli4@wpi.edu)
Teaching Assistant in Robotics Engineering,
Worcester Polytechnic Institute
"""


# Code starts here:

import argparse
import numpy as np
import cv2
import torch
import os
import glob
import re
import skimage
import sys
from skimage.feature import peak_local_max
from TestPhase2 import load_model 

# Add any python libraries here
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Phase1', 'Code'))
from Stitching import Panorama, sequential_pairs, match, project, accept_pair, plausible, dlt


class LearnedPairwise:
    """
    Pairwise homographies from the network, for Panorama(...).run(pairwise=...).

    Same hybrid idea as estimate_homography_hybrid: every classical match gives a pair of 128x128
    patches centred on the two features, the network predicts H4Pt for that pair, and the predicted
    homography that agrees with the most matches wins. The winner is then refit with normalized DLT
    on its inliers, because a raw network homography can sit a pixel or two off and that error
    wrecks the focal estimate and leaves a ghosted panorama. If the refit overlap correlation is
    below 0.90, the classical RANSAC homography is kept when it lines the overlap up better.
    """

    def __init__(self, pano, model, device, thresh=3.0, patch=128, batch=32):
        self.p, self.model, self.device, self.thresh, self.patch = pano, model, device, thresh, patch
        self.batch = batch
        self.log = []
        self.fallbacks = 0

    def _predict(self, i, j, corners):
        """Run the network on match-centred patches, a few dozen at a time.
        Building one float stack for every match exhausts RAM on long videos."""
        p = self.patch
        imgs = self.p.images
        preds = []
        with torch.no_grad():
            for s in range(0, len(corners), self.batch):
                chunk = corners[s:s + self.batch]
                stack = np.empty((len(chunk), p, p, 6), np.float32)
                for n, ((x1, y1), (x2, y2)) in enumerate(chunk):
                    stack[n, :, :, :3] = imgs[i][y1:y1 + p, x1:x1 + p]
                    stack[n, :, :, 3:] = imgs[j][y2:y2 + p, x2:x2 + p]
                stack *= 1.0 / 255.0
                preds.append(self.model(torch.from_numpy(stack).to(self.device)).detach().cpu().numpy())
                del stack
        return np.concatenate(preds)

    def __call__(self, i, j):
        (d1, p1), (d2, p2) = self.p.feats[i], self.p.feats[j]
        m = match(d1, d2)
        if len(m) < 8:
            return None
        a, b = p1[m[:, 0]], p2[m[:, 1]]
        h, w = self.p.images[i].shape[:2]
        r = self.patch // 2
        tl1, tl2 = np.round(a).astype(int) - r, np.round(b).astype(int) - r
        ok = np.all((tl1 >= 0) & (tl1 + self.patch <= [w, h]) & (tl2 >= 0) & (tl2 + self.patch <= [w, h]), 1)
        if ok.sum() < 4:
            return None
        corners = list(zip(tl1[ok], tl2[ok]))
        h4 = self._predict(i, j, corners)
        ca = np.float32([[0, 0], [self.patch - 1, 0], [0, self.patch - 1], [self.patch - 1, self.patch - 1]])
        best, best_inl = None, None
        for k, (o1, o2) in enumerate(corners):
            H = cv2.getPerspectiveTransform(np.float32(ca + o1), np.float32(ca + h4[k].reshape(4, 2) + o2))
            inl = np.linalg.norm(project(H, a) - b, axis=1) < self.thresh
            if best_inl is None or inl.sum() > best_inl.sum():
                best, best_inl = H, inl
        if best is not None and best_inl is not None and int(best_inl.sum()) >= 4:
            Href = dlt(a[best_inl], b[best_inl])
            if plausible(Href, self.p.w, self.p.h):
                inl = np.linalg.norm(project(Href, a) - b, axis=1) < self.thresh
                if inl.sum() >= 4:
                    best, best_inl = Href, inl
        ncc = self.p.overlap_ncc(i, j, best) if best is not None else -1.0
        learned_ok = (best is not None and accept_pair(int(best_inl.sum()), len(m))
                      and plausible(best, self.p.w, self.p.h) and ncc >= 0.55)
        if not learned_ok or ncc < 0.90:
            alt = self.p.classical_pair(i, j)
            alt_ncc = self.p.overlap_ncc(i, j, alt[0]) if alt is not None else -1.0
            if alt is not None and (not learned_ok or alt_ncc > ncc):
                self.fallbacks += 1
                H, aa, bb, ni, nm = alt
                err = np.linalg.norm(project(H, aa) - bb, axis=1)
                self.log.append((i, j, int(ni), int(nm), float(np.median(err))))
                return alt
            if not learned_ok:
                return None
        err = np.linalg.norm(project(best, a[best_inl]) - b[best_inl], axis=1)
        self.log.append((i, j, int(best_inl.sum()), len(m), float(np.median(err))))
        return best, a[best_inl], b[best_inl], int(best_inl.sum()), len(m)


def stitch_global(images, model, device, output_folder=None, max_dim=1000, window=6):
    """Learned pairwise homographies + the shared global alignment and multi-band blending."""
    scaled = []
    for n, img in enumerate(images):
        k = max_dim / max(img.shape[:2])
        scaled.append(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img)
        images[n] = None
    pano = Panorama(scaled)
    pano.detect()
    learned = LearnedPairwise(pano, model, device)
    pairs = sequential_pairs(len(scaled), window) if len(scaled) > 12 else None
    full, cropped = pano.run(pairs, pairwise=learned)
    if learned.log:
        med = np.median([e[4] for e in learned.log])
        print(f"learned pairwise: {len(learned.log)} pairs, median inlier reprojection {med:.2f} px, "
              f"classical fallbacks {learned.fallbacks}")
    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
        cv2.imwrite(os.path.join(output_folder, 'mypano_uncropped.jpg'), full)
    print(f"Used {len(pano.used)} of {len(scaled)} images ({pano.mode} projection); dropped: {pano.dropped}")
    return cropped


def compute_ssd(pts1, pts2, H):
    """
    Compute sum of squared differences (SSD) between transformed points and target points.
    SSD(p'i, H*pi) = ||p'i - H*pi||^2
    
    Args:
        pts1: Nx2 array of points pi from image 1
        pts2: Nx2 array of points p'i from image 2
        H: 3x3 homography matrix
    
    Returns:
        ssd: array of SSD values for each point pair
    """
    ones = np.ones((len(pts1), 1))
    pts1_homogeneous = np.hstack([pts1, ones])
    
    transformed = H @ pts1_homogeneous.T
    transformed = transformed.T
    
    w = transformed[:, 2:3]
    epsilon = 1e-10
    w_sign = np.sign(w)
    w_sign = np.where(w_sign == 0, 1, w_sign)
    w_safe = np.where(np.abs(w) > epsilon, w, w_sign * epsilon)
    transformed_cartesian = transformed[:, :2] / w_safe
    
    invalid_mask = np.abs(w.flatten()) < epsilon
    ssd = np.sum((transformed_cartesian - pts2)**2, axis=1)
    ssd[invalid_mask] = np.inf
    
    return ssd


def compute_homography_least_squares(pts1, pts2):
    """
    Re-compute least-squares H^ estimate on all inliers using DLT.
    
    Args:
        pts1: Nx2 array of points from image 1
        pts2: Nx2 array of points from image 2
    
    Returns:
        H: 3x3 homography matrix
    """
    A = []
    for i in range(len(pts1)):
        x1, y1 = pts1[i]
        x2, y2 = pts2[i]
        A.append([-x1, -y1, -1, 0, 0, 0, x2*x1, x2*y1, x2])
        A.append([0, 0, 0, -x1, -y1, -1, y2*x1, y2*y1, y2])
    
    A = np.array(A)
    
    U, S, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    
    H = H / H[2, 2]
    
    return H


def ransac_homography(pts1, pts2, threshold=5.0, max_iterations=2000, min_inlier_ratio=0.9):
    """
    RANSAC algorithm for robust homography estimation.
    
    Args:
        pts1: Nx2 array of points pi from image 1
        pts2: Nx2 array of points p'i from image 2
        threshold: SSD threshold τ for inlier detection
        max_iterations: Maximum number of RANSAC iterations
        min_inlier_ratio: Minimum ratio of inliers to stop early
    
    Returns:
        best_H: Best homography matrix (3x3)
        inlier_mask: Boolean array indicating which matches are inliers
    """
    if len(pts1) < 4:
        raise ValueError("Need at least 4 point correspondences for RANSAC")
    
    best_inliers = []
    best_H = None
    best_inlier_count = 0
    
    for iteration in range(max_iterations):
        indices = np.random.choice(len(pts1), 4, replace=False)
        sample_pts1 = pts1[indices].astype(np.float32)
        sample_pts2 = pts2[indices].astype(np.float32)
        
        H = cv2.getPerspectiveTransform(sample_pts1, sample_pts2)
        
        ssd = compute_ssd(pts1, pts2, H)
        inlier_mask = ssd < threshold
        inlier_count = np.sum(inlier_mask)
        
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_inliers = inlier_mask
            best_H = H
            
            inlier_ratio = inlier_count / len(pts1)
            if inlier_ratio >= min_inlier_ratio:
                break
    
    if best_inlier_count >= 4:
        inlier_pts1 = pts1[best_inliers].astype(np.float32)
        inlier_pts2 = pts2[best_inliers].astype(np.float32)
        best_H = compute_homography_least_squares(inlier_pts1, inlier_pts2)
    
    return best_H, best_inliers


def detect_corners(image, nbest=500):
    """
    Detect Harris corners and apply ANMS.
    
    Args:
        image: Input image (BGR or grayscale)
        nbest: Number of best corners to keep after ANMS
    
    Returns:
        corners: Nx2 array of corner coordinates [y, x]
        corner_response: Corner response map
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    blockSize = 5
    ksize = 3
    k = 0.01
    
    corner_response = cv2.cornerHarris(gray, blockSize, ksize, k)
    
    nstrong = peak_local_max(corner_response, min_distance=20)
    
    if len(nstrong) == 0:
        return np.array([]), corner_response
    
    r = np.full(len(nstrong), np.inf)
    
    for i in range(len(nstrong)):
        xi = nstrong[i][1]
        yi = nstrong[i][0]
        for j in range(len(nstrong)):
            xj = nstrong[j][1]
            yj = nstrong[j][0]
            if corner_response[yj, xj] > corner_response[yi, xi]:
                ED = ((xj-xi)**2)+((yi-yj)**2)
                if ED < r[i]:
                    r[i] = ED
    
    sorted_indices = np.argsort(r)[::-1]
    best_corners = nstrong[sorted_indices[:min(nbest, len(nstrong))]]
    
    return best_corners, corner_response


def extract_feature_descriptors(image, corners, patch_size=41, descriptor_size=8):
    """
    Extract feature descriptors for given corner locations.
    
    Args:
        image: Input image (BGR or grayscale)
        corners: Nx2 array of corner coordinates [y, x]
        patch_size: Size of patch around corner
        descriptor_size: Size to subsample descriptor to
    
    Returns:
        descriptors: Nx64 array of feature descriptors
        valid_corners: Filtered corners that have valid descriptors
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    half_size = patch_size // 2
    descriptors = []
    valid_corners = []
    
    for y, x in corners:
        if (y - half_size < 0 or y + half_size + 1 >= gray.shape[0] or 
            x - half_size < 0 or x + half_size + 1 >= gray.shape[1]):
            continue
        
        patch = gray[y - half_size:y + half_size + 1, x - half_size:x + half_size + 1]
        
        blurred = cv2.GaussianBlur(patch, (5, 5), 2)
        
        subsampled = cv2.resize(blurred, (descriptor_size, descriptor_size), interpolation=cv2.INTER_AREA)
        
        descriptor = subsampled.reshape(64, 1).flatten()
        
        mean = np.mean(descriptor)
        std = np.std(descriptor)
        
        if std > 0:
            descriptor = (descriptor - mean) / std
        else:
            descriptor = descriptor - mean
        
        descriptors.append(descriptor)
        valid_corners.append([y, x])
    
    return np.array(descriptors), np.array(valid_corners)


def match_features(descriptors1, descriptors2, corners1, corners2, ratio_threshold=0.8):
    """
    Match features using SSD ratio test.
    
    Args:
        descriptors1: Mx64 array of descriptors from image 1
        descriptors2: Nx64 array of descriptors from image 2
        corners1: Mx2 array of corners from image 1
        corners2: Nx2 array of corners from image 2
        ratio_threshold: Ratio threshold for accepting matches
    
    Returns:
        matches: List of (idx1, idx2) tuples for matched features
    """
    if len(descriptors2) < 2:
        return []
    
    matches = []
    
    for i in range(len(descriptors1)):
        desc_i = descriptors1[i]
        ssd = np.sum((descriptors2 - desc_i)**2, axis=1)
        
        sorted_indices = np.argsort(ssd)
        
        best_match_idx = sorted_indices[0]
        best_match_dist = ssd[best_match_idx]
        
        second_best_match_idx = sorted_indices[1]
        second_best_match_dist = ssd[second_best_match_idx]
        
        ratio = best_match_dist / second_best_match_dist if second_best_match_dist > 0 else float('inf')
        
        if ratio < ratio_threshold:
            matches.append((i, best_match_idx))
    
    used1 = set()
    used2 = set()
    unique_matches = []
    
    for idx1, idx2 in matches:
        if idx1 not in used1 and idx2 not in used2:
            unique_matches.append((idx1, idx2))
            used1.add(idx1)
            used2.add(idx2)
    
    return unique_matches


def validate_homography(H, img_shape, max_scale=10.0, max_shear=5.0, max_perspective=0.02):
    """
    Validate if a homography is reasonable for panorama stitching.
    Rejects extreme warps that are likely incorrect.
    Very relaxed parameters for multi-level hierarchical stitching.
    
    Args:
        H: 3x3 homography matrix
        img_shape: Shape of the image (height, width)
        max_scale: Maximum allowed scale factor (default 10.0 for multi-level)
        max_shear: Maximum allowed shear (default 5.0 for wide panoramas)
        max_perspective: Maximum allowed perspective distortion
    
    Returns:
        bool: True if homography is valid, False otherwise
    """
    if H is None:
        return False
    
    # Check for degenerate homography
    det = np.linalg.det(H)
    if np.abs(det) < 1e-8:
        return False
    
    # Normalize homography
    H_norm = H / H[2, 2]
    
    # Check perspective terms - very relaxed for wide panoramas
    if np.abs(H_norm[2, 0]) > max_perspective or np.abs(H_norm[2, 1]) > max_perspective:
        return False
    
    # Extract affine part for scale and shear analysis
    A = H_norm[:2, :2]
    
    # Compute SVD to get scale information
    try:
        U, s, Vt = np.linalg.svd(A)
    except:
        return False
    
    # Check scale factors - very relaxed
    if s.max() > max_scale or s.min() < 1.0/max_scale:
        return False
    
    # Check condition number - very relaxed
    if s.max() / (s.min() + 1e-8) > max_scale * 3:
        return False
    
    # Check for extreme shear - very relaxed
    shear = np.abs(A[0, 1]) + np.abs(A[1, 0])
    if shear > max_shear:
        return False
    
    # Test corner warping - very relaxed bounds
    h, w = img_shape[:2]
    corners = np.array([
        [0, 0, 1],
        [w, 0, 1],
        [0, h, 1],
        [w, h, 1]
    ], dtype=np.float32).T
    
    warped = H_norm @ corners
    warped = warped[:2] / warped[2:]
    
    # Check for NaN or Inf
    if np.any(~np.isfinite(warped)):
        return False
    
    # Very relaxed displacement bounds for multi-level stitching
    max_displacement = 10 * max(h, w)
    if np.any(np.abs(warped) > max_displacement):
        return False
    
    return True


def h4pt_to_homography(h4pt_pred, patch_top_left, patch_size=128):
    """
    Convert H4Pt prediction (local patch coordinates) to global homography matrix.
    
    The model was trained on patches extracted from the SAME spatial location,
    with one image warped. H4Pt represents corner displacement: CB - CA.
    
    Args:
        h4pt_pred: 8-element array (4 corners x 2 coords, displacement in patch coords)
        patch_top_left: [x, y] location of patch top-left in global coords
        patch_size: Size of patch (128x128)
    
    Returns:
        H: 3x3 homography matrix mapping points from image 1 to image 2
    """
    # Define corners of patch A in local patch coordinates (x, y format)
    # Order: top-left, top-right, bottom-left, bottom-right
    CA_local = np.array([
        [0, 0],
        [patch_size-1, 0],
        [0, patch_size-1],
        [patch_size-1, patch_size-1]
    ], dtype=np.float32)
    
    # Corners of patch B = corners of patch A + predicted displacement
    # This is what the model outputs: CB - CA
    CB_local = CA_local + h4pt_pred.reshape(4, 2)
    
    # Convert from local patch coordinates to global image coordinates
    # patch_top_left is [x, y] in global image coordinates
    CA_global = CA_local + np.array(patch_top_left, dtype=np.float32)
    CB_global = CB_local + np.array(patch_top_left, dtype=np.float32)
    
    # Compute H that maps img1 -> img2 (CA_global -> CB_global)
    H = cv2.getPerspectiveTransform(CA_global, CB_global)
    
    return H


def h4pt_to_homography_hybrid(h4pt_pred, patch1_top_left, patch2_top_left, patch_size=128):
    """
    Convert H4Pt prediction to global homography for the hybrid approach.
    
    In the hybrid approach, patches are extracted from DIFFERENT locations:
    - Patch 1 is centered on a feature in image 1
    - Patch 2 is centered on the matching feature in image 2
    
    The DL model predicts H4Pt (corner displacements) in local patch coordinates.
    We convert to global coordinates using the known patch positions.
    
    Args:
        h4pt_pred: 8-element array of corner displacements in local patch coords
        patch1_top_left: [x, y] top-left of patch in image 1 (global coords)
        patch2_top_left: [x, y] top-left of patch in image 2 (global coords)
        patch_size: Size of each patch (default 128)
    
    Returns:
        H: 3x3 homography matrix mapping image 1 -> image 2 in global coordinates
    """
    # Corners in local patch coordinates: top-left, top-right, bottom-left, bottom-right
    CA_local = np.array([
        [0, 0],
        [patch_size - 1, 0],
        [0, patch_size - 1],
        [patch_size - 1, patch_size - 1]
    ], dtype=np.float32)
    
    # DL model predicts displacement: CB_local = CA_local + H4Pt
    CB_local = CA_local + h4pt_pred.reshape(4, 2)
    
    # Convert to global image coordinates using each patch's position
    # Patch 1 corners in image 1 global coords
    CA_global = CA_local + np.array(patch1_top_left, dtype=np.float32)
    # Patch 2 corners in image 2 global coords
    CB_global = CB_local + np.array(patch2_top_left, dtype=np.float32)
    
    # Compute homography: maps image 1 points -> image 2 points
    H = cv2.getPerspectiveTransform(CA_global, CB_global)
    
    return H


def estimate_homography_hybrid(img1, img2, model, device, nbest=500,
                                ransac_thresh=5.0, ransac_max_iter=1000,
                                ransac_inlier_ratio=0.9):
    """
    Estimate homography using hybrid approach:
    Classical feature detection + DL homography prediction + RANSAC.
    
    Pipeline:
    1. Detect features in both images using Harris corners + ANMS
    2. Extract feature descriptors and match between images (SSD ratio test)
    3. For each matched feature pair:
       - Extract 128x128 patch centered on the feature in image 1
       - Extract 128x128 patch centered on the matching feature in image 2
       - Stack the two patches and predict H4Pt using the deep learning model
       - Convert local H4Pt prediction to a global homography matrix
    4. RANSAC to select the best homography:
       - For each candidate H, compute SSD(p'_i, H * p_i) for all correspondences
       - Count inliers where SSD < threshold (tau)
       - Keep the H with the largest set of inliers
       - Early termination if inlier ratio >= target (e.g. 90%)
    
    Args:
        img1: First image (BGR, uint8 or float32)
        img2: Second image (BGR, uint8 or float32)
        model: Trained HomographyNet model
        device: torch device
        nbest: Number of best corners to keep from ANMS
        ransac_thresh: SSD threshold tau for inlier detection
        ransac_max_iter: Maximum number of RANSAC iterations Nmax
        ransac_inlier_ratio: Minimum inlier ratio for early termination (e.g. 0.9 = 90%)
    
    Returns:
        H: Best homography matrix (3x3) mapping img1 -> img2, or None if failed
        inlier_count: Number of inliers for the best homography
        inlier_ratio: Percentage of inliers (0.0 if failed)
    """
    # Normalize images to float32 in [0, 1] range
    if img1.dtype == np.uint8:
        img1_float = img1.astype(np.float32) / 255.0
    else:
        img1_float = img1.astype(np.float32)
    
    if img2.dtype == np.uint8:
        img2_float = img2.astype(np.float32) / 255.0
    else:
        img2_float = img2.astype(np.float32)
    
    # ---- Step 1: Classical feature detection (Harris corners + ANMS) ----
    print("Step 1: Detecting corners (Harris + ANMS)...")
    corners1, _ = detect_corners(img1, nbest=nbest)
    corners2, _ = detect_corners(img2, nbest=nbest)
    
    if len(corners1) == 0 or len(corners2) == 0:
        print("Warning: No corners detected in one or both images")
        return None, 0, 0.0

    print(f"  Image 1: {len(corners1)} corners, Image 2: {len(corners2)} corners")
    
    # ---- Step 2: Extract descriptors and match features ----
    print("Step 2: Extracting descriptors and matching features...")
    descriptors1, valid_corners1 = extract_feature_descriptors(img1, corners1)
    descriptors2, valid_corners2 = extract_feature_descriptors(img2, corners2)
    
    if len(descriptors1) == 0 or len(descriptors2) == 0:
        print("Warning: No valid descriptors extracted")
        return None, 0, 0.0
    
    matches = match_features(descriptors1, descriptors2, valid_corners1, valid_corners2)
    
    if len(matches) < 4:
        print(f"Warning: Not enough matches ({len(matches)}) for homography estimation")
        return None, 0, 0.0
    
    print(f"  {len(descriptors1)} desc in img1, {len(descriptors2)} in img2 -> {len(matches)} matches")
    
    # ---- Step 3: Extract feature-centered patches and predict H with DL model ----
    # For each matched pair (f1 in img1, f2 in img2):
    #   - Extract 128x128 patch centered on f1 from image 1
    #   - Extract 128x128 patch centered on f2 from image 2
    #   - Stack patches and feed through the DL network to get H4Pt
    #   - Convert local H4Pt to global homography
    print("Step 3: Extracting feature-centered patches and predicting H with DL model...")
    patch_size = 128
    half_patch = patch_size // 2
    
    homography_candidates = []
    valid_pts1 = []  # Feature positions [x, y] in image 1
    valid_pts2 = []  # Feature positions [x, y] in image 2
    
    model.eval()
    with torch.no_grad():
        for idx1, idx2 in matches:
            # Corners stored as [y, x] (row, col)
            y1, x1 = valid_corners1[idx1]
            y2, x2 = valid_corners2[idx2]
            
            # Top-left of 128x128 patch centered on each feature
            p1_x, p1_y = x1 - half_patch, y1 - half_patch
            p2_x, p2_y = x2 - half_patch, y2 - half_patch
            
            # Check bounds for patch centered on feature in image 1
            if (p1_y < 0 or p1_y + patch_size > img1_float.shape[0] or
                p1_x < 0 or p1_x + patch_size > img1_float.shape[1]):
                continue
            
            # Check bounds for patch centered on feature in image 2
            if (p2_y < 0 or p2_y + patch_size > img2_float.shape[0] or
                p2_x < 0 or p2_x + patch_size > img2_float.shape[1]):
                continue
            
            # Extract 128x128 patches centered on the matched features
            patch1 = img1_float[p1_y:p1_y + patch_size, p1_x:p1_x + patch_size]
            patch2 = img2_float[p2_y:p2_y + patch_size, p2_x:p2_x + patch_size]
            
            if patch1.shape[0] != patch_size or patch1.shape[1] != patch_size:
                continue
            if patch2.shape[0] != patch_size or patch2.shape[1] != patch_size:
                continue
            
            # Stack patches depth-wise: (128, 128, 6) for RGB
            stacked = np.concatenate([patch1, patch2], axis=-1)
            stacked_tensor = torch.from_numpy(stacked).unsqueeze(0).to(device)
            
            # Predict H4Pt using the deep learning model
            h4pt_pred = model(stacked_tensor).cpu().numpy()[0]
            
            try:
                # Convert local H4Pt to global homography matrix
                # patch1_top_left and patch2_top_left encode the feature translation
                H = h4pt_to_homography_hybrid(
                    h4pt_pred,
                    patch1_top_left=[p1_x, p1_y],
                    patch2_top_left=[p2_x, p2_y],
                    patch_size=patch_size
                )
                
                # Validate: reject degenerate or extreme homographies
                if validate_homography(H, img2_float.shape):
                    homography_candidates.append(H)
                    valid_pts1.append([x1, y1])
                    valid_pts2.append([x2, y2])
            except Exception:
                continue
    
    if len(homography_candidates) < 4:
        print(f"Warning: Not enough valid homography candidates ({len(homography_candidates)})")
        return None, 0, 0.0
    
    print(f"  Generated {len(homography_candidates)} valid homography candidates from DL model")
    
    # ---- Step 4: RANSAC to select the best homography ----
    # Test each DL-predicted homography against ALL feature correspondences.
    # The homography with the most inliers wins.
    # Inlier criterion: SSD(p'_i, H * p_i) < tau
    print("Step 4: RANSAC - selecting best homography...")
    valid_pts1 = np.array(valid_pts1, dtype=np.float32)
    valid_pts2 = np.array(valid_pts2, dtype=np.float32)
    n_correspondences = len(valid_pts1)
    
    best_H = None
    best_inlier_count = 0
    best_inlier_mask = None
    
    # Iterate through all DL-predicted candidate homographies
    num_to_test = min(ransac_max_iter, len(homography_candidates))
    for i in range(num_to_test):
        H_candidate = homography_candidates[i]
        
        # Compute SSD(p'_i, H * p_i) for all correspondences
        ssd = compute_ssd(valid_pts1, valid_pts2, H_candidate)
        inlier_mask = ssd < ransac_thresh
        inlier_count = np.sum(inlier_mask)
        
        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_H = H_candidate
            best_inlier_mask = inlier_mask
            
            # Early termination if inlier ratio exceeds target (e.g. 90%)
            if inlier_count / n_correspondences >= ransac_inlier_ratio:
                print(f"  Early termination at candidate {i+1}/{num_to_test}: "
                      f"{inlier_count}/{n_correspondences} inliers "
                      f"({inlier_count/n_correspondences*100:.1f}%)")
                break
    
    if best_H is not None:
        inlier_ratio = best_inlier_count / n_correspondences * 100
        print(f"  RANSAC result: {best_inlier_count}/{n_correspondences} inliers ({inlier_ratio:.1f}%)")
        print(f"  Best homography matrix:")
        for row in best_H:
            print(f"    [{row[0]:12.6f}  {row[1]:12.6f}  {row[2]:12.6f}]")
    else:
        inlier_ratio = 0.0
        print("  RANSAC failed: no valid homography found")
    
    return best_H, best_inlier_count, inlier_ratio


def poisson_blend(warped_img, base_img, warped_mask, blend_mode='simple'):
    """
    Blend warped image into base image using Poisson blending or simple blending.
    
    Args:
        warped_img: Warped image to blend (float32, 0-1 range)
        base_img: Base image to blend into (float32, 0-1 range)
        warped_mask: Mask indicating valid pixels in warped image (uint8, 0-255)
        blend_mode: 'simple' or 'poisson'
    
    Returns:
        result: Blended image (float32, 0-1 range)
    """
    if blend_mode == 'simple':
        # Simple warp-and-place: warped image goes down first, base image on top
        result = base_img.copy()
        
        # Place warped pixels wherever base image is empty
        warped_alpha = (warped_mask > 0)
        base_alpha = (np.sum(base_img, axis=2) > 0)
        
        # Fill empty regions with warped image
        fill_mask = warped_alpha & ~base_alpha
        result[fill_mask] = warped_img[fill_mask]
        
        return result
    
    elif blend_mode == 'poisson':
        result = base_img.copy()
        
        try:
            # Ensure mask is uint8
            warped_mask_uint8 = warped_mask.astype(np.uint8)
            
            # Find valid region
            y_coords, x_coords = np.where(warped_mask_uint8 > 128)
            if len(y_coords) == 0:
                return result
            
            # Get bounding box of the mask
            y_min, y_max = y_coords.min(), y_coords.max()
            x_min, x_max = x_coords.min(), x_coords.max()
            
            # Add padding to avoid boundary issues
            padding = 10
            y_min = max(0, y_min - padding)
            y_max = min(result.shape[0], y_max + padding)
            x_min = max(0, x_min - padding)
            x_max = min(result.shape[1], x_max + padding)
            
            # Check if ROI is valid
            if y_max <= y_min or x_max <= x_min:
                print("Invalid ROI, falling back to simple blending")
                return poisson_blend(warped_img, base_img, warped_mask, 'simple')
            
            # Extract ROI
            roi_height = y_max - y_min
            roi_width = x_max - x_min
            
            # Extract sub-regions
            warped_roi = warped_img[y_min:y_max, x_min:x_max]
            base_roi = result[y_min:y_max, x_min:x_max]
            mask_roi = warped_mask_uint8[y_min:y_max, x_min:x_max]
            
            # Convert to uint8 for seamlessClone
            warped_roi_uint8 = (warped_roi * 255.0).astype(np.uint8)
            base_roi_uint8 = (base_roi * 255.0).astype(np.uint8)
            
            # Center of the mask within ROI
            y_coords_roi, x_coords_roi = np.where(mask_roi > 128)
            if len(y_coords_roi) == 0:
                return result
                
            center_y_roi = int(np.mean(y_coords_roi))
            center_x_roi = int(np.mean(x_coords_roi))
            center = (center_x_roi, center_y_roi)
            
            # Ensure center is within bounds
            if not (0 <= center[0] < roi_width and 0 <= center[1] < roi_height):
                print("Center out of bounds, falling back to simple blending")
                return poisson_blend(warped_img, base_img, warped_mask, 'simple')
            
            # Perform Poisson blending on ROI
            blended_roi = cv2.seamlessClone(warped_roi_uint8, base_roi_uint8, mask_roi, center, cv2.NORMAL_CLONE)
            
            # Convert back to float32
            blended_roi_float = blended_roi.astype(np.float32) / 255.0
            
            # Place back into result
            result[y_min:y_max, x_min:x_max] = blended_roi_float
            
            return result
            
        except Exception as e:
            print(f"Poisson blending failed: {e}, falling back to simple blending")
            return poisson_blend(warped_img, base_img, warped_mask, 'simple')
    
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode}")


def stitch_pair(img1, img2, model, device, blend_mode='simple', level=0):
    """
    Stitch two images together.
    
    Args:
        img1: First image (BGR, uint8 or float32)
        img2: Second image (BGR, uint8 or float32)
        model: Trained HomographyNet model
        device: torch device
        blend_mode: 'simple' or 'poisson'
    
    Returns:
        result: Stitched panorama (uint8) or None if stitching failed
    """
    # Convert to float32 if needed
    if img1.dtype == np.uint8:
        img1_float = img1.astype(np.float32) / 255.0
    else:
        img1_float = img1.astype(np.float32)
    
    if img2.dtype == np.uint8:
        img2_float = img2.astype(np.float32) / 255.0
    else:
        img2_float = img2.astype(np.float32)
    
    # Estimate homography
    H, inlier_count, inlier_ratio = estimate_homography_hybrid(img1_float, img2_float, model, device)
    
    if H is None:
        print("Warning: Failed to estimate homography, cannot stitch this pair")
        return None
    
    # Quality gate: require both sufficient inliers AND sufficient ratio
    if level == 0:
        if inlier_ratio < 10:
            print(f"Warning: Inlier ratio too low ({inlier_ratio:.1f}%). Need >=10%. Skipping merge.")
            return None
        if inlier_count < 10 and inlier_ratio < 15.0:
            print(f"Warning: Homography quality too low (inliers={inlier_count}, ratio={inlier_ratio:.1f}%). "
                f"Need >=10 inliers AND >=15% ratio. Skipping merge.")
            return None
    if level == 1:
        if inlier_count< 2:
            print(f"Warning: Insufficient inliers ({inlier_count}). Need >=2. Skipping merge.")
            return None
        if inlier_count < 10 and inlier_ratio < 10.0:
            print(f"Warning: Homography quality too low (inliers={inlier_count}, ratio={inlier_ratio:.1f}%). "
                f"Need >=10 inliers AND >=15% ratio. Skipping merge.")
            return None
    print(f"Computing canvas size and warping...")
    h1, w1 = img1_float.shape[:2]
    h2, w2 = img2_float.shape[:2]
    
    # Get corners of both images
    corners_img1 = np.array([
        [0, 0],
        [w1, 0],
        [0, h1],
        [w1, h1]
    ], dtype=np.float32)
    
    corners_img2 = np.array([
        [0, 0],
        [w2, 0],
        [0, h2],
        [w2, h2]
    ], dtype=np.float32)
    
    # Warp img2 corners using homography
    # H maps img1 -> img2, so we need the inverse to warp img2 -> img1
    H_inv = np.linalg.inv(H)
    corners_img2_h = np.hstack([corners_img2, np.ones((4, 1))])
    warped_corners = (H_inv @ corners_img2_h.T).T
    warped_corners = warped_corners[:, :2] / warped_corners[:, 2:]
    
    # Find bounding box
    all_corners = np.vstack([warped_corners, corners_img1])
    xmin, ymin = np.floor(all_corners.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_corners.max(axis=0)).astype(int)
    
    # Translation to bring all content into positive coordinates
    tx, ty = -xmin, -ymin
    T = np.array([
        [1, 0, tx],
        [0, 1, ty],
        [0, 0, 1]
    ], dtype=np.float32)
    
    output_size = (xmax - xmin, ymax - ymin)
    
    # Warp img2 to the new canvas using inverse homography
    warped_img2 = cv2.warpPerspective(img2_float, T @ H_inv, output_size, flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpPerspective(
        np.ones((h2, w2), dtype=np.uint8) * 255,
        T @ H_inv, output_size, flags=cv2.INTER_LINEAR
    )
    
    # Place img1 on canvas
    canvas = np.zeros((output_size[1], output_size[0], 3), dtype=np.float32)
    canvas[ty:ty+h1, tx:tx+w1] = img1_float
    
    # Blend
    result = poisson_blend(warped_img2, canvas, warped_mask, blend_mode)
    
    return (result * 255.0).astype(np.uint8)


def stitch_recursive(images, model, device, blend_mode='simple', output_folder=None, level=0, image_names=None):
    """
    Stitch images recursively in pairs (hierarchical stitching).
    
    Level 0: [img1, img2, img3, img4, img5, img6, img7, img8]
    Level 1: [img1+2, img3+4, img5+6, img7+8]
    Level 2: [(img1+2)+(img3+4), (img5+6)+(img7+8)]
    Level 3: [final panorama]
    
    Args:
        images: List of images (BGR, uint8)
        model: Trained HomographyNet model
        device: torch device
        blend_mode: 'simple' or 'poisson'
        output_folder: Optional folder to save intermediate results
        level: Recursion level (for logging)
        image_names: Optional list of image names for logging
    
    Returns:
        result: Final stitched panorama (uint8)
    """
    if len(images) == 0:
        return None
    
    if len(images) == 1:
        return images[0]
    
    print(f"\n{'='*60}")
    print(f"LEVEL {level}: Stitching {len(images)} images into {(len(images)+1)//2} panoramas")
    print(f"{'='*60}")
    
    # Stitch pairs at this level
    stitched = []
    stitched_names = []
    for i in range(0, len(images), 2):
        if i + 1 < len(images):
            name1 = image_names[i] if image_names and i < len(image_names) else f"img{i}"
            name2 = image_names[i+1] if image_names and i+1 < len(image_names) else f"img{i+1}"
            print(f"\nLevel {level}, Pair {i//2} (file: level{level}_pair{i//2}.jpg): "
                  f"Stitching [{name1}] + [{name2}]")
            result = stitch_pair(images[i], images[i+1], model, device, blend_mode, level=level)
            
            if result is not None:
                stitched.append(result)
                stitched_names.append(f"({name1}+{name2})")
                
                # Save intermediate result
                if output_folder is not None:
                    os.makedirs(output_folder, exist_ok=True)
                    intermediate_path = os.path.join(output_folder, f'level{level}_pair{i//2}.jpg')
                    cv2.imwrite(intermediate_path, result)
                    print(f"Saved to {intermediate_path}")
            else:
                # If stitching failed, drop both images entirely
                print(f"Pair stitching failed, dropping both [{name1}] and [{name2}]")
        else:
            # Odd image, carry forward
            name_odd = image_names[i] if image_names and i < len(image_names) else f"img{i}"
            print(f"\nLevel {level}: Carrying forward [{name_odd}] (odd one out)")
            stitched.append(images[i])
            stitched_names.append(name_odd)
    
    # Recurse to next level
    if len(stitched) == 0:
        # All pairs failed — keep the first image so we don't lose everything
        print(f"Warning: All pairs at level {level} failed. Keeping first image as fallback.")
        fallback_name = image_names[0] if image_names else "img0"
        stitched.append(images[0])
        stitched_names.append(fallback_name)
    
    if len(stitched) == 1:
        return stitched[0]
    else:
        return stitch_recursive(stitched, model, device, blend_mode, output_folder, level + 1, stitched_names)


def stitch_sequential(images, model, device, blend_mode='simple', output_folder=None):
    """
    Stitch images sequentially: img1+img2, then result+img3, etc.
    
    Args:
        images: List of images (BGR, uint8)
        model: Trained HomographyNet model
        device: torch device
        blend_mode: 'simple' or 'poisson'
        output_folder: Optional folder to save intermediate results
    
    Returns:
        result: Final stitched panorama
    """
    if len(images) == 0:
        return None
    
    if len(images) == 1:
        return images[0]
    
    result = images[0].astype(np.float32) / 255.0
    
    for i in range(1, len(images)):
        print(f"\n{'='*60}")
        print(f"Stitching image {i+1}/{len(images)}")
        print(f"{'='*60}")
        
        next_img = images[i].astype(np.float32) / 255.0
        
        H, inlier_count, inlier_ratio = estimate_homography_hybrid(result, next_img, model, device)
        
        if H is None:
            print(f"Warning: Failed to estimate homography for image {i+1}, skipping")
            continue
        
        if inlier_count < 15 and inlier_ratio < 15.0:
            print(f"Warning: Homography quality too low (inliers={inlier_count}, ratio={inlier_ratio:.1f}%). "
                  f"Need >=10 inliers AND >=15% ratio. Skipping image {i+1}.")
            continue
        
        print(f"Computing canvas size and warping...")
        h_result, w_result = result.shape[:2]
        h_next, w_next = next_img.shape[:2]
        
        corners_result = np.array([
            [0, 0],
            [w_result, 0],
            [0, h_result],
            [w_result, h_result]
        ], dtype=np.float32)
        
        corners_next = np.array([
            [0, 0],
            [w_next, 0],
            [0, h_next],
            [w_next, h_next]
        ], dtype=np.float32)
        
        corners_next_h = np.hstack([corners_next, np.ones((4, 1))])
        # H maps result -> next, so we need inverse to warp next -> result
        H_inv = np.linalg.inv(H)
        warped_corners = (H_inv @ corners_next_h.T).T
        warped_corners = warped_corners[:, :2] / warped_corners[:, 2:]
        
        all_corners = np.vstack([warped_corners, corners_result])
        xmin, ymin = np.floor(all_corners.min(axis=0)).astype(int)
        xmax, ymax = np.ceil(all_corners.max(axis=0)).astype(int)
        
        tx, ty = -xmin, -ymin
        T = np.array([
            [1, 0, tx],
            [0, 1, ty],
            [0, 0, 1]
        ], dtype=np.float32)
        
        output_size = (xmax - xmin, ymax - ymin)
        
        # Use inverse homography to warp next image into result's space
        warped_next = cv2.warpPerspective(next_img, T @ H_inv, output_size, flags=cv2.INTER_LINEAR)
        warped_mask = cv2.warpPerspective(
            np.ones((h_next, w_next), dtype=np.uint8) * 255,
            T @ H_inv, output_size, flags=cv2.INTER_LINEAR
        )
        
        canvas = np.zeros((output_size[1], output_size[0], 3), dtype=np.float32)
        canvas[ty:ty+h_result, tx:tx+w_result] = result
        
        result = poisson_blend(warped_next, canvas, warped_mask, blend_mode)
        
        if output_folder is not None:
            os.makedirs(output_folder, exist_ok=True)
            intermediate_path = os.path.join(output_folder, f'intermediate_{i}.jpg')
            cv2.imwrite(intermediate_path, (result * 255.0).astype(np.uint8))
            print(f"Saved intermediate result to {intermediate_path}")
    
    return (result * 255.0).astype(np.uint8)


def main():
    Parser = argparse.ArgumentParser()
    Parser.add_argument('--mode', default='supervised', 
                        help='"supervised" (or "Sup") or "unsupervised" (or "Unsup"). Default "supervised"')
    Parser.add_argument('--ModelPath', default=None,
                        help='Path to trained model checkpoint. If not provided, uses default based on mode')
    Parser.add_argument('--input_folder', default=None,
                        help='Path to folder containing input images (alternative to --files)')
    Parser.add_argument('--output_folder', default=None,
                        help='Path to folder to save output panorama and intermediate results')
    Parser.add_argument('--blend_mode', default='simple', choices=['simple', 'poisson'],
                        help='Blending mode: "simple" (overwrite) or "poisson" (seamless). Default "simple"')
    Parser.add_argument('--stitch_mode', default='global', choices=['global', 'sequential', 'recursive'],
                        help='Stitching mode: "global" (learned pairwise homographies, joint alignment, multi-band '
                             'blending), "sequential" (left-to-right) or "recursive" (hierarchical pairs). Default "global"')
    Parser.add_argument('files', nargs='*', help='Input image files (alternative to --input_folder)')
    
    Args = Parser.parse_args()
    mode = Args.mode
    model_path = Args.ModelPath
    input_folder = Args.input_folder
    output_folder = Args.output_folder
    blend_mode = Args.blend_mode
    stitch_mode = Args.stitch_mode
    files = Args.files
    
    if input_folder is not None:
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        files = []
        for ext in image_extensions:
            files.extend(glob.glob(os.path.join(input_folder, ext)))
        files = sorted(list(set(files)), key=lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', f)])
        print(f"Found {len(files)} images in {input_folder}")
    
    if len(files) == 0:
        print("Error: No input files specified. Use --input_folder or provide files as arguments.")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if mode.lower() in ['unsupervised', 'unsup']:
        model_type = 'Unsup'
        default_checkpoint = '../Checkpoints_Unsup/140model.ckpt'
    else:
        model_type = 'Sup'
        default_checkpoint = '../Checkpoints/140model.ckpt'
    
    checkpoint_path = model_path if model_path is not None else default_checkpoint
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found: {checkpoint_path}")
        return
    
    model, is_unsupervised = load_model(checkpoint_path, device, model_type)
    print(f"Loaded {model_type} model from {checkpoint_path}")
    
    print(f"\nLoading {len(files)} images...")
    print(f"File order (sorted): {files}")
    images = []
    image_names = []
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"Warning: Could not read {f}")
            continue
        images.append(img)
        image_names.append(os.path.basename(f))
        print(f"  [{len(images)-1}] Loaded: {f} ({img.shape[1]}x{img.shape[0]})")
    
    if len(images) == 0:
        print("Error: No valid images loaded")
        return
    
    print(f"\n{'='*60}")
    print(f"Starting panorama stitching with {len(images)} images")
    print(f"Blend mode: {blend_mode}")
    print(f"Stitch mode: {stitch_mode}")
    print(f"{'='*60}\n")
    
    if stitch_mode == 'global':
        pano = stitch_global(images, model, device, output_folder)
    elif stitch_mode == 'recursive':
        pano = stitch_recursive(images, model, device, blend_mode, output_folder, image_names=image_names)
    else:
        pano = stitch_sequential(images, model, device, blend_mode, output_folder)
    
    if pano is None:
        print("Error: Stitching failed")
        return
    
    if output_folder is not None:
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(output_folder, 'mypano.jpg')
    else:
        output_path = 'mypano.jpg'
    
    cv2.imwrite(output_path, pano)
    print(f"\n{'='*60}")
    print(f"Final panorama saved to: {output_path}")
    print(f"Panorama size: {pano.shape[1]}x{pano.shape[0]}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

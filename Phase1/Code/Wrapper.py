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

import numpy as np
import cv2
import os
import argparse
import glob
import re

# Add any python libraries here
import skimage

from Stitching import Panorama, sequential_pairs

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
	# Convert to homogeneous coordinates
	ones = np.ones((len(pts1), 1))
	pts1_homogeneous = np.hstack([pts1, ones])
	
	# Transform points using homography: H*pi
	transformed = H @ pts1_homogeneous.T
	transformed = transformed.T
	
	# Convert back to Cartesian coordinates
	# Handle division by zero: add small epsilon to prevent divide by zero
	w = transformed[:, 2:3]
	epsilon = 1e-10
	# Add epsilon to w to prevent division by zero (points with w near zero become outliers)
	# Ensure w_safe is never zero: if |w| <= epsilon, use epsilon with the sign of w (or 1 if w is 0)
	w_sign = np.sign(w)
	w_sign = np.where(w_sign == 0, 1, w_sign)  # Handle case where w is exactly 0
	w_safe = np.where(np.abs(w) > epsilon, w, w_sign * epsilon)
	transformed_cartesian = transformed[:, :2] / w_safe
	
	# For points where w was very small, assign very large SSD (treat as outliers)
	invalid_mask = np.abs(w.flatten()) < epsilon
	ssd = np.sum((transformed_cartesian - pts2)**2, axis=1)
	ssd[invalid_mask] = np.inf
	
	return ssd

def compute_homography_least_squares(pts1, pts2):
	"""
	Re-compute least-squares H^ estimate on all inliers using DLT (Direct Linear Transform).
	
	Args:
		pts1: Nx2 array of points from image 1
		pts2: Nx2 array of points from image 2
	
	Returns:
		H: 3x3 homography matrix
	"""
	# Build the A matrix for DLT
	A = []
	for i in range(len(pts1)):
		x1, y1 = pts1[i]
		x2, y2 = pts2[i]
		A.append([-x1, -y1, -1, 0, 0, 0, x2*x1, x2*y1, x2])
		A.append([0, 0, 0, -x1, -y1, -1, y2*x1, y2*y1, y2])
	
	A = np.array(A)
	
	# Solve Ah = 0 using SVD
	U, S, Vt = np.linalg.svd(A)
	H = Vt[-1].reshape(3, 3)
	
	# Normalize H
	H = H / H[2, 2]
	
	return H

def ransac_homography(pts1, pts2, threshold=5.0, max_iterations=2000, min_inlier_ratio=0.9):
	"""
	RANSAC algorithm for robust homography estimation.
	
	The RANSAC steps:
	1. Select four feature pairs (at random), pi from image 1, p'i from image 2.
	2. Compute homography H between the previously picked point pairs.
	3. Compute inliers where SSD(p'i, H*pi) < τ
	4. Repeat until Nmax iterations or >90% inliers
	5. Keep largest set of inliers
	6. Re-compute least-squares H^ estimate on all of the inliers.
	
	Args:
		pts1: Nx2 array of points pi from image 1
		pts2: Nx2 array of points p'i from image 2
		threshold: SSD threshold τ for inlier detection
		max_iterations: Maximum number of RANSAC iterations (Nmax)
		min_inlier_ratio: Minimum ratio of inliers to stop early (e.g., 0.9 for 90%)
	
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
		# Step 1: Select four feature pairs (at random), pi from image 1, p'i from image 2
		indices = np.random.choice(len(pts1), 4, replace=False)
		sample_pts1 = pts1[indices].astype(np.float32)
		sample_pts2 = pts2[indices].astype(np.float32)
		
		# Step 2: Compute homography H between the previously picked point pairs
		H = cv2.getPerspectiveTransform(sample_pts1, sample_pts2)
		
		# Step 3: Compute inliers where SSD(p'i, H*pi) < τ
		ssd = compute_ssd(pts1, pts2, H)
		inlier_mask = ssd < threshold
		inlier_count = np.sum(inlier_mask)
		
		# Step 4: Keep largest set of inliers
		if inlier_count > best_inlier_count:
			best_inlier_count = inlier_count
			best_inliers = inlier_mask
			best_H = H
			
			# Early termination if we found more than some percentage of inliers (e.g., 90%)
			inlier_ratio = inlier_count / len(pts1)
			if inlier_ratio >= min_inlier_ratio:
				break
	
	# Step 6: Re-compute least-squares H^ estimate on all of the inliers
	if best_inlier_count >= 4:
		inlier_pts1 = pts1[best_inliers].astype(np.float32)
		inlier_pts2 = pts2[best_inliers].astype(np.float32)
		best_H = compute_homography_least_squares(inlier_pts1, inlier_pts2)
	
	return best_H, best_inliers

def generate_pano(images, iter=0, output_dir='.'):
	print(f'Iteration: {iter}, stitching {len(images)} images')
	gray = []

	for i in images:
		g = cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)
		gray.append(g)
	"""
	Corner Detection
	Save Corner detection output as corners.png
	"""
	corners = []

	# Harris corners parameters
	blockSize = 5
	ksize = 3
	k = 0.01

	# Find corners in each image, then return images with corner features highlighted
	for i in range(len(images)):
		out = np.copy(images[i])
		c = cv2.cornerHarris(gray[i], blockSize, ksize, k)
		corners.append(c)

		# make corners visible and color them red
		d = cv2.dilate(c, None)
		#out[d > 0.01*d.max()] = [0,0,255]
		out[d > 0] = [0,0,255]
		cv2.imwrite(os.path.join(output_dir, f'corners{i}.png'), out)
		print(f'Detected {len(c)} corners in image {i}')


	"""
	Perform ANMS: Adaptive Non-Maximal Suppression
	Save ANMS output as anms.png
	"""
	# Number of points to keep
	nbest = 500

	# Algorithm as described in assignment spec
	for n in range(len(corners)):
		out = np.copy(images[n])
		cimg = corners[n]

		nstrong = skimage.feature.peak_local_max(cimg, min_distance=20)
		r = np.full(len(nstrong), np.inf)
		
		for i in range(len(nstrong)):
			xi = nstrong[i][1]
			yi = nstrong[i][0]
			for j in range(len(nstrong)):
				xj = nstrong[j][1]
				yj = nstrong[j][0]
				if cimg[yj, xj] > cimg[yi, xi]:
					ED = ((xj-xi)**2)+((yi-yj)**2)
					if ED < r[i]:
						r[i] = ED

		# sort local maxima based on algorithm output in descending order, then take the nbest candidates
		s = nstrong[np.argsort(r)[::-1][:nbest]]

		# Rebuild the corners list keeping only the nbest candidates
		z = np.zeros_like(cimg)
		for y, x in s:
			z[y][x] = cimg[y][x]
		
		corners[n] = z
		
		# As above, output image with corners highlighted
		d = cv2.dilate(corners[n], None)
		
		#out[d > 0.01*d.max()] = [0,0,255]
		out[d > 0] = [0,0,255]
		cv2.imwrite(os.path.join(output_dir, f'anms{n}.png'), out)
		print(f'Found {nbest} best corners via ANMS in image {n}')
		

	"""
	Feature Descriptors
	Save Feature Descriptor output as FD.png
	"""

	patch_size = 41
	half_size = patch_size // 2 # this will be 20 for a 41x41 patch
	descriptor_size = 8

	all_descriptors = []
	all_coordinates = []

	for n in range(len(images)):
		keypoints = []
		descriptors = []

		keypoint_coords= np.argwhere(corners[n] > 0)

		for y,x in keypoint_coords:
			# Check if patch is within image boundaries
			if (y - half_size < 0 or y + half_size + 1 >= gray[n].shape[0] or 
			x - half_size < 0 or x + half_size + 1 >= gray[n].shape[1]):
				continue # skip if patch is outside image boundaries

			# Extract patch from image
			patch = gray[n][y - half_size:y + half_size + 1, x - half_size:x + half_size + 1]

			#Apply Gaussian blur to the patch
			blurred = cv2.GaussianBlur(patch, (5, 5), 2)

			#Subsample blurred output to 8x8
			subsampled = cv2.resize(blurred, (descriptor_size, descriptor_size), interpolation=cv2.INTER_AREA)

			#Reshape to 64x1 vector
			descriptor = subsampled.reshape(64, 1).flatten()

			#Standardize to have zero mean and unit variance
			mean = np.mean(descriptor)
			std = np.std(descriptor)

			if std > 0:
				descriptor = (descriptor - mean) / std
			else:
				descriptor = descriptor - mean
			
			descriptors.append(descriptor)
			keypoints.append([y, x])

		all_descriptors.append(np.array(descriptors))
		all_coordinates.append(np.array(keypoints))

		#Visualize feature descriptors and keypoints
		out = np.copy(images[n])
		for y, x in keypoints:
			cv2.circle(out, (x, y), 5, (0, 0, 255), -1)
		cv2.imwrite(os.path.join(output_dir, f'fd{n}.png'), out)
		print(f'Extracted {len(keypoints)} features from image {n}')

	"""
	Feature Matching
	Save Feature Matching output as matching.png
	Match features between ALL image pairs (not just consecutive)
	"""

	ratio_threshold = 0.8
	# Store matches in 2D structure: match_results[i][j] = (good_matches, kp1, kp2, coords1, coords2)
	match_results = {}
	
	#Match features between ALL image pairs
	for img1_idx in range(len(images)):
		match_results[img1_idx] = {}
		for img2_idx in range(img1_idx + 1, len(images)):
			all_descriptors_img1 = all_descriptors[img1_idx]
			all_descriptors_img2 = all_descriptors[img2_idx]
			all_coordinates_img1 = all_coordinates[img1_idx]
			all_coordinates_img2 = all_coordinates[img2_idx]

			matches = []
			good_matches = []
			
			#Convert coordinates to cv2.Keypoint format for visualization
			kp1 = [cv2.KeyPoint(float(all_coordinates_img1[i][1]), float(all_coordinates_img1[i][0]), 1) for i in range(len(all_coordinates_img1))]
			kp2 = [cv2.KeyPoint(float(all_coordinates_img2[i][1]), float(all_coordinates_img2[i][0]), 1) for i in range(len(all_coordinates_img2))]
			
			# Need at least 2 descriptors in img2 for ratio test
			if len(all_descriptors_img2) < 2:
				match_results[img1_idx][img2_idx] = ([], kp1, kp2, all_coordinates_img1, all_coordinates_img2)
				continue
			
			for i in range(len(all_descriptors_img1)):
				desc_i_from_img1 = all_descriptors_img1[i]
				#compute sum of squared differences between desc_i_from_img1 and all descriptors in all_descriptors_img2
				#Uses broadcasting to avoid nested loops
				ssd = np.sum((all_descriptors_img2 - desc_i_from_img1)**2, axis=1)

				sorted_indices = np.argsort(ssd)

				best_match_idx = sorted_indices[0]
				best_match_dist = ssd[best_match_idx]

				second_best_match_idx = sorted_indices[1]
				second_best_match_dist = ssd[second_best_match_idx]

				ratio = best_match_dist / second_best_match_dist if second_best_match_dist > 0 else float('inf')

				matches.append(cv2.DMatch(i, best_match_idx, best_match_dist))

				if ratio < ratio_threshold:
					good_matches.append(matches[-1])

			good_matches.sort(key=lambda m: m.distance)

			used1 = set()
			used2 = set()
			unique_matches = []

			for m in good_matches:
				if m.queryIdx not in used1 and m.trainIdx not in used2:
					unique_matches.append(m)
					used1.add(m.queryIdx)
					used2.add(m.trainIdx)

			good_matches = unique_matches

			#Draw matches for visualization
			matched_img = cv2.drawMatches(images[img1_idx], kp1, images[img2_idx], kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
			cv2.imwrite(os.path.join(output_dir, f'matching{img1_idx}-{img2_idx}.png'), matched_img)
			print(f'Found {len(good_matches)} good matches between images {img1_idx} and {img2_idx}')
			
			# Store for RANSAC
			match_results[img1_idx][img2_idx] = (good_matches, kp1, kp2, all_coordinates_img1, all_coordinates_img2)

	"""
	Refine: RANSAC, Estimate Homography, Build Match Graph
	"""
	
	# RANSAC parameters
	threshold = 5.0  # τ - SSD threshold
	max_iterations = 2000  # Nmax - maximum number of iterations
	min_inlier_ratio = 0.95  # 95% inlier ratio for early stopping (used in RANSAC)
	
	# Match graph connectivity structure
	# connectivity[i] = list of (j, H_ij, inlier_count, inlier_ratio)
	# H_ij transforms points from image i to image j
	connectivity = {i: [] for i in range(len(images))}
	
	# Adaptive thresholds for adding edges to connectivity graph
	# For small image sets (4 or fewer), use more lenient thresholds to ensure connectivity
	if len(images) <= 4:
		min_inlier_count = 10  # Lower threshold for small sets
		min_inlier_ratio_for_edge = 0.2  # Lower ratio threshold for small sets
	else:
		min_inlier_count = 30  # Standard threshold for larger sets
		min_inlier_ratio_for_edge = 0.3  # Standard ratio threshold for larger sets
	
	# Store all candidate edges (even if they don't meet thresholds) for fallback
	candidate_edges = []  # List of (img1_idx, img2_idx, H_ij, inlier_count, inlier_ratio, good_matches, kp1, kp2, all_coordinates_img1, all_coordinates_img2)
	
	# Apply RANSAC to all image pairs
	for img1_idx in range(len(images)):
		for img2_idx in range(img1_idx + 1, len(images)):
			# Get stored match data
			if img2_idx not in match_results[img1_idx]:
				continue
			
			good_matches, kp1, kp2, all_coordinates_img1, all_coordinates_img2 = match_results[img1_idx][img2_idx]
			
			if len(good_matches) < 4:
				print(f'Warning: Not enough matches ({len(good_matches)}) for RANSAC between images {img1_idx} and {img2_idx}')
				continue
			
			# Extract point coordinates from good matches
			# pi from image 1, p'i from image 2
			pts1 = []  # pi from image 1
			pts2 = []  # p'i from image 2
			for match in good_matches:
				idx1 = match.queryIdx
				idx2 = match.trainIdx
				# Note: coordinates are stored as [y, x], but we need [x, y] for homography
				pts1.append([all_coordinates_img1[idx1][1], all_coordinates_img1[idx1][0]])  # [x, y]
				pts2.append([all_coordinates_img2[idx2][1], all_coordinates_img2[idx2][0]])  # [x, y]
			
			pts1 = np.array(pts1)
			pts2 = np.array(pts2)
			
			# Apply RANSAC
			try:
				H_ij, inlier_mask = ransac_homography(pts1, pts2, threshold, max_iterations, min_inlier_ratio)
				
				if H_ij is not None:
					inlier_count = np.sum(inlier_mask)
					inlier_ratio = inlier_count / len(good_matches) if len(good_matches) > 0 else 0.0
					
					# Store candidate edge for potential fallback
					candidate_edges.append((img1_idx, img2_idx, H_ij, inlier_count, inlier_ratio, good_matches, kp1, kp2, all_coordinates_img1, all_coordinates_img2, inlier_mask))
					
					# Add edge if it meets quality thresholds
					if inlier_count >= min_inlier_count and inlier_ratio >= min_inlier_ratio_for_edge:
						# Store edge from img1_idx to img2_idx
						connectivity[img1_idx].append((img2_idx, H_ij, inlier_count, inlier_ratio))
						
						# Store reverse edge from img2_idx to img1_idx (H_ji = inv(H_ij))
						H_ji = np.linalg.inv(H_ij)
						connectivity[img2_idx].append((img1_idx, H_ji, inlier_count, inlier_ratio))
						
						inlier_matches = [good_matches[i] for i in range(len(good_matches)) if inlier_mask[i]]
						
						# Visualize inlier matches after RANSAC (outliers removed)
						matched_img = cv2.drawMatches(images[img1_idx], kp1, images[img2_idx], kp2, inlier_matches, None, 
													  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
						cv2.imwrite(os.path.join(output_dir, f'matching_ransac{img1_idx}-{img2_idx}.png'), matched_img)
						
						print(f'RANSAC: {inlier_count} inliers ({inlier_ratio:.2%} ratio) between images {img1_idx} and {img2_idx} - EDGE ADDED')
					else:
						print(f'RANSAC: {inlier_count} inliers ({inlier_ratio:.2%} ratio) between images {img1_idx} and {img2_idx} - EDGE REJECTED (below thresholds)')
				else:
					print(f'RANSAC failed for images {img1_idx} and {img2_idx}')
			except Exception as e:
				print(f'RANSAC error for images {img1_idx} and {img2_idx}: {e}')
	
	# Fallback: If no edges were added and we have candidate edges, add the best ones to ensure connectivity
	if all(len(connectivity[i]) == 0 for i in range(len(images))) and len(candidate_edges) > 0:
		print('Warning: No edges met strict thresholds. Using fallback: adding best candidate edges to ensure connectivity.')
		# Sort candidates by inlier count (descending), then by inlier ratio
		candidate_edges.sort(key=lambda x: (x[3], x[4]), reverse=True)
		
		# Add edges until we have connectivity
		added_edges = set()
		for img1_idx, img2_idx, H_ij, inlier_count, inlier_ratio, good_matches, kp1, kp2, all_coordinates_img1, all_coordinates_img2, inlier_mask in candidate_edges:
			edge_key = (min(img1_idx, img2_idx), max(img1_idx, img2_idx))
			if edge_key in added_edges:
				continue
			
			# Add edge even if it doesn't meet strict thresholds (but must have at least 4 inliers)
			if inlier_count >= 4:
				connectivity[img1_idx].append((img2_idx, H_ij, inlier_count, inlier_ratio))
				H_ji = np.linalg.inv(H_ij)
				connectivity[img2_idx].append((img1_idx, H_ji, inlier_count, inlier_ratio))
				added_edges.add(edge_key)
				
				inlier_matches = [good_matches[i] for i in range(len(good_matches)) if inlier_mask[i]]
				
				# Visualize inlier matches after RANSAC (outliers removed)
				matched_img = cv2.drawMatches(images[img1_idx], kp1, images[img2_idx], kp2, inlier_matches, None, 
											  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
				cv2.imwrite(os.path.join(output_dir, f'matching_ransac{img1_idx}-{img2_idx}.png'), matched_img)
				
				print(f'FALLBACK: Added edge between images {img1_idx} and {img2_idx} with {inlier_count} inliers ({inlier_ratio:.2%} ratio)')
				
				# Check if we have enough connectivity (all images connected)
				# Simple check: if we have at least (n-1) edges for n images, we likely have connectivity
				total_edges = sum(len(connectivity[i]) for i in range(len(images))) // 2  # Divide by 2 since each edge is stored twice
				if total_edges >= len(images) - 1:
					break

	"""
	Find Connected Component and Select Reference Image
	"""
	
	# Handle edge case: no connectivity at all
	if all(len(connectivity[i]) == 0 for i in range(len(images))):
		print('Warning: No matches found between any image pairs. Returning first image.')
		if len(images) > 0:
			return images[0]
		else:
			return None
	
	# Handle edge case: single image
	if len(images) == 1:
		return images[0]
	
	# Select reference image: image with most edges (most connected)
	ref_idx = max(range(len(images)), key=lambda i: len(connectivity[i]))
	print(f'Selected reference image: {ref_idx} (has {len(connectivity[ref_idx])} connections)')
	
	# Edge case: reference image has no connections
	if len(connectivity[ref_idx]) == 0:
		print('Warning: Reference image has no connections. Returning first image.')
		return images[0]
	
	# BFS to find connected component starting from reference
	connected_images = set()
	parent_map = {}  # Maps child -> parent in BFS tree
	edge_map = {}  # Maps (parent, child) -> (H, inlier_count) for homography composition
	
	queue = [ref_idx]
	connected_images.add(ref_idx)
	parent_map[ref_idx] = None  # Reference has no parent
	
	while queue:
		current = queue.pop(0)
		for neighbor, H_current_to_neighbor, inlier_count, inlier_ratio in connectivity[current]:
			if neighbor not in connected_images:
				connected_images.add(neighbor)
				parent_map[neighbor] = current
				edge_map[(current, neighbor)] = (H_current_to_neighbor, inlier_count)
				queue.append(neighbor)
	
	connected_images = sorted(list(connected_images))
	print(f'Connected component contains {len(connected_images)} images: {connected_images}')
	
	# Edge case: only reference image in connected component
	if len(connected_images) == 1:
		print('Warning: Only reference image in connected component. Returning reference image.')
		return images[ref_idx]
	
	# Discard isolated images
	isolated = [i for i in range(len(images)) if i not in connected_images]
	if isolated:
		print(f'Discarding {len(isolated)} isolated images: {isolated}')
	
	"""
	Compute Composite Homographies to Reference Frame
	"""
	
	# H_to_ref[i] transforms points from image i to reference frame
	H_to_ref = {}
	H_to_ref[ref_idx] = np.eye(3)  # Identity for reference image
	
	# BFS traversal to compute composite homographies
	queue = [ref_idx]
	while queue:
		current = queue.pop(0)
		for neighbor, H_current_to_neighbor, _, _ in connectivity[current]:
			if neighbor in connected_images and neighbor not in H_to_ref:
				# H_current_to_neighbor transforms from current to neighbor
				# We need H_neighbor_to_ref which transforms from neighbor to reference
				# H_neighbor_to_ref = H_current_to_ref @ H_neighbor_to_current
				# where H_neighbor_to_current = inv(H_current_to_neighbor)
				H_neighbor_to_current = np.linalg.inv(H_current_to_neighbor)
				H_to_ref[neighbor] = H_to_ref[current] @ H_neighbor_to_current
				queue.append(neighbor)
	
	print(f'Computed composite homographies for {len(H_to_ref)} images to reference frame')

	"""
	Image Warping + Blending
	Save Panorama output as mypano.png
	Global warping: all images warped to reference frame and blended
	"""
	
	# Compute global bounding box from all transformed corners
	all_corners = []
	
	for img_idx in connected_images:
		img = images[img_idx]
		# Get 4 corners of image
		corners = np.array([
			[0, 0], 
			[0, img.shape[0]], 
			[img.shape[1], img.shape[0]], 
			[img.shape[1], 0]
		], dtype=np.float32)
		
		# Transform corners to reference frame
		corners_homogeneous = np.hstack((corners, np.ones((4, 1))))
		corners_transformed = (H_to_ref[img_idx] @ corners_homogeneous.T).T
		corners_transformed = corners_transformed[:, :2] / corners_transformed[:, 2:3]
		
		all_corners.append(corners_transformed)
	
	# Find bounding box
	all_corners_array = np.vstack(all_corners)
	origin = np.int64(np.floor(all_corners_array.min(axis=0)))
	end = np.int64(np.ceil(all_corners_array.max(axis=0)))
	
	# Compute translation matrix to shift coordinate system
	translate = np.array([
		[1, 0, -origin[0]], 
		[0, 1, -origin[1]], 
		[0, 0, 1]
	])
	
	# Canvas size
	canvas_size = (int(end[0] - origin[0]), int(end[1] - origin[1]))
	print(f'Canvas size: {canvas_size}')
	
	# Warp all images to canvas
	warped_images = []
	warped_masks = []
	
	for img_idx in connected_images:
		img = images[img_idx]
		# Composite transformation: translate @ H_to_ref[img_idx]
		composite_H = translate @ H_to_ref[img_idx]
		print(composite_H)
		
		# Warp image
		warped = cv2.warpPerspective(img, composite_H, canvas_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
		warped_images.append(warped)
		
		# Create mask for valid pixels (non-black regions)
		mask = (warped.sum(axis=2) > 0).astype(np.uint8) * 255
		warped_masks.append(mask)
		
		# Save individual warped images for debugging
		cv2.imwrite(os.path.join(output_dir, f'warped{img_idx}_iter{iter}.png'), warped)
	
	# Blend all warped images
	# Initialize canvas with zeros
	canvas = np.zeros((canvas_size[1], canvas_size[0], 3), dtype=np.uint8)
	canvas_mask = np.zeros((canvas_size[1], canvas_size[0]), dtype=np.uint8)
	
	# Simple overwrite blending: process images in order, later images overwrite earlier ones
	# This matches the original behavior
	for i, (warped_img, mask) in enumerate(zip(warped_images, warped_masks)):
		# Find where this image has valid pixels
		valid_pixels = mask > 0
		
		# Overwrite canvas with warped image where valid
		canvas[valid_pixels] = warped_img[valid_pixels]
		canvas_mask[valid_pixels] = 255
	
	# Save intermediate panorama
	cv2.imwrite(os.path.join(output_dir, f'pano_iter{iter}_global.png'), canvas)
	
	print(f'Created global panorama with {len(connected_images)} images')
	return canvas

def find_image_files(data_dir):
	"""
	Find all image files (jpg, jpeg, png) in a directory, sorted by name.
	Returns list of full paths to image files.
	"""
	image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
	image_list = []
	for ext in image_extensions:
		image_list.extend(glob.glob(os.path.join(data_dir, ext)))
	# Remove duplicates (case-insensitive filesystems may return same file twice)
	# Use dict.fromkeys to preserve order while removing duplicates
	image_list = list(dict.fromkeys(image_list))
	# natural order, so video frames 2.jpg, 10.jpg stay in capture order
	image_list.sort(key=lambda f: [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', os.path.basename(f))])
	return image_list


def stitch_global(images, output_dir, max_dim=1000, window=6):
	"""
	Global pipeline from Stitching.py: every image is aligned jointly (bundle adjustment) instead of
	chaining homographies, then gain-compensated and multi-band blended. Long sequences such as video
	frames only try pairs within `window` frames of each other.
	"""
	scaled = []
	for img in images:
		k = max_dim / max(img.shape[:2])
		scaled.append(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img)
	pano = Panorama(scaled)
	pairs = sequential_pairs(len(scaled), window) if len(scaled) > 12 else None
	full, cropped = pano.run(pairs)
	cv2.imwrite(os.path.join(output_dir, 'mypano_uncropped.png'), full)
	print(f'Used {len(pano.used)} of {len(scaled)} images ({pano.mode} projection); dropped: {pano.dropped}')
	return cropped

def discover_sets(data_base_dir, set_type):
	"""
	Discover all available sets in the data directory.
	
	Args:
		data_base_dir: Base directory containing Train/ and Test/ subdirectories
		set_type: 'Train' or 'Test'
	
	Returns:
		List of set names (e.g., ['Set1', 'Set2', 'TestSet1', 'TestSet2'])
	"""
	set_dir = os.path.join(data_base_dir, set_type)
	if not os.path.isdir(set_dir):
		return []
	
	# Look for directories matching Set* or TestSet* pattern
	all_dirs = [d for d in os.listdir(set_dir) if os.path.isdir(os.path.join(set_dir, d))]
	sets = [d for d in all_dirs if d.startswith('Set') or d.startswith('TestSet')]
	sets.sort()
	return sets

def process_set(data_base_dir, set_type, set_name, output_base_dir, method='global', max_dim=1000):
	"""
	Process a single set (train or test).
	
	Args:
		data_base_dir: Base directory containing Train/ and Test/ subdirectories
		set_type: 'Train' or 'Test'
		set_name: Name of the set (e.g., 'Set1', 'TestSet2')
		output_base_dir: Base output directory (Code/Output)
	"""
	# Construct data directory path
	data_dir = os.path.join(data_base_dir, set_type, set_name)
	data_dir = os.path.normpath(data_dir)
	
	if not os.path.isdir(data_dir):
		print(f"Warning: Data directory does not exist: {data_dir}")
		return
	
	# Find all image files in the set
	image_list = find_image_files(data_dir)
	
	if len(image_list) == 0:
		print(f"Warning: No image files found in {data_dir}")
		return
	
	# Create output directory: Code/Output/Test/Set1/ or Code/Output/Train/Set1/
	# Extract set number from set_name (e.g., 'Set1' -> 'Set1', 'TestSet2' -> 'Set2')
	set_num = set_name
	if set_name.startswith('TestSet'):
		set_num = 'Set' + set_name[7:]  # Remove 'Test' prefix
	elif not set_name.startswith('Set'):
		set_num = 'Set' + set_name
	
	output_dir = os.path.join(output_base_dir, set_type, set_num)
	output_dir = os.path.normpath(output_dir)
	os.makedirs(output_dir, exist_ok=True)
	
	print(f"\n{'='*60}")
	print(f"Processing {set_type} {set_name}")
	print(f"Data directory: {data_dir}")
	print(f"Output directory: {output_dir}")
	print(f"Found {len(image_list)} images")
	print(f"{'='*60}\n")
	
	# Read images
	images = []
	for img_path in image_list:
		data = cv2.imread(img_path)
		if data is None:
			print(f"Warning: Could not read image: {img_path}")
			continue
		images.append(data)
	
	if len(images) == 0:
		print(f"Error: No valid images found in {data_dir}")
		return
	
	# Generate panorama
	if method == 'legacy':
		mypano = generate_pano(images, iter=0, output_dir=output_dir)
	else:
		mypano = stitch_global(images, output_dir, max_dim=max_dim)
	
	# Save final panorama
	output_pano_path = os.path.join(output_dir, 'mypano.png')
	cv2.imwrite(output_pano_path, mypano)
	print(f"\nPanorama saved to: {output_pano_path}")

def main():
	# Parse Command Line arguments
	Parser = argparse.ArgumentParser(description='Panorama Stitching with various run modes')
	Parser.add_argument('--mode', type=str, default='test',
						choices=['test', 'train', 'all_test', 'all_train', 'all'],
						help='Run mode: test (one test set), train (one train set), all_test (all test sets), all_train (all train sets), all (all sets). Default: test')
	Parser.add_argument('--set', type=int, default=1,
						help='Set number to process when mode is "test" or "train". Default: 1')
	Parser.add_argument('--method', type=str, default='global', choices=['global', 'legacy'],
						help='global: bundle-adjusted, blended pipeline (Stitching.py); legacy: original chained '
							 'homographies with overwrite compositing. Default: global')
	Parser.add_argument('--input_folder', type=str, default=None,
						help='Stitch every image in this folder (e.g. extracted video frames) instead of a data set')
	Parser.add_argument('--output', type=str, default=None,
						help='Output folder for --input_folder. Default: Code/Output/<folder name>')
	Parser.add_argument('--max_dim', type=int, default=1000,
						help='Working resolution (longest side) for the global method. Default: 1000')
	
	Args = Parser.parse_args()
	mode = Args.mode
	set_num = Args.set
	method, max_dim = Args.method, Args.max_dim
	
	# Get the directory where this script is located
	script_dir = os.path.dirname(os.path.abspath(__file__))
	# Go up one level to Phase1 directory, then into Data
	data_base_dir = os.path.join(script_dir, '..', 'Data')
	data_base_dir = os.path.normpath(data_base_dir)
	
	# Output base directory: Code/Output
	output_base_dir = os.path.join(script_dir, 'Output')
	output_base_dir = os.path.normpath(output_base_dir)
	
	if Args.input_folder:
		folder = os.path.normpath(Args.input_folder)
		out_dir = Args.output or os.path.join(output_base_dir, os.path.basename(folder))
		os.makedirs(out_dir, exist_ok=True)
		images = [im for im in (cv2.imread(f) for f in find_image_files(folder)) if im is not None]
		print(f'Stitching {len(images)} images from {folder}')
		if method == 'legacy':
			pano = generate_pano(images, iter=0, output_dir=out_dir)
		else:
			pano = stitch_global(images, out_dir, max_dim=max_dim)
		cv2.imwrite(os.path.join(out_dir, 'mypano.png'), pano)
		print(f'Panorama saved to: {os.path.join(out_dir, "mypano.png")}')
		return

	# Process based on mode
	if mode == 'test':
		# Process one specific test set
		set_name = f'TestSet{set_num}'
		process_set(data_base_dir, 'Test', set_name, output_base_dir, method, max_dim)
	
	elif mode == 'train':
		# Process one specific train set
		set_name = f'Set{set_num}'
		process_set(data_base_dir, 'Train', set_name, output_base_dir, method, max_dim)
	
	elif mode == 'all_test':
		# Process all test sets
		sets = discover_sets(data_base_dir, 'Test')
		if len(sets) == 0:
			print("No test sets found!")
			return
		print(f"Found {len(sets)} test sets: {sets}")
		for set_name in sets:
			process_set(data_base_dir, 'Test', set_name, output_base_dir, method, max_dim)
	
	elif mode == 'all_train':
		# Process all train sets
		sets = discover_sets(data_base_dir, 'Train')
		if len(sets) == 0:
			print("No train sets found!")
			return
		print(f"Found {len(sets)} train sets: {sets}")
		for set_name in sets:
			process_set(data_base_dir, 'Train', set_name, output_base_dir, method, max_dim)
	
	elif mode == 'all':
		# Process all train and test sets
		test_sets = discover_sets(data_base_dir, 'Test')
		train_sets = discover_sets(data_base_dir, 'Train')
		
		if len(test_sets) == 0 and len(train_sets) == 0:
			print("No sets found!")
			return
		
		print(f"Found {len(test_sets)} test sets and {len(train_sets)} train sets")
		
		# Process all test sets
		if len(test_sets) > 0:
			print("\n" + "="*60)
			print("Processing all TEST sets")
			print("="*60)
			for set_name in test_sets:
				process_set(data_base_dir, 'Test', set_name, output_base_dir, method, max_dim)
		
		# Process all train sets
		if len(train_sets) > 0:
			print("\n" + "="*60)
			print("Processing all TRAIN sets")
			print("="*60)
			for set_name in train_sets:
				process_set(data_base_dir, 'Train', set_name, output_base_dir, method, max_dim)
	
	print("\n" + "="*60)
	print("All processing complete!")
	print("="*60)

if __name__ == "__main__":
    main()

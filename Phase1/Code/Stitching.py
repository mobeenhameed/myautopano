"""
Panorama stitching core shared by the classical (Phase 1) and learned (Phase 2) pipelines.

Pairwise stage:   SIFT features -> ratio-test matching -> RANSAC homography
                  -> a second plane is fitted when the first leaves the overlap misaligned
                  (close-range scenes with camera translation, such as a board in front of a wall)
Global stage:     match graph -> focal estimate -> maximum spanning tree -> rotation bundle adjustment
                  -> per-camera focal ray adjustment -> horizon (wave) correction; if rotation-only
                  cannot explain the matches (camera translation), a joint planar homography
                  adjustment onto the reference image instead
Compositing:      spherical or planar warp -> gain compensation -> multi-band blending -> crop.
                  Views near the spherical pole are recentered onto the equator before the warp,
                  then the panorama is rotated upright.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from skimage.feature import peak_local_max


# --------------------------------------------------------------------------- features

def harris_anms(gray, nbest=600, min_distance=6):
	"""Harris corners followed by adaptive non-maximal suppression. Returns Nx2 [x, y]."""
	R = cv2.cornerHarris(np.float32(gray), 5, 3, 0.04)
	peaks = peak_local_max(R, min_distance=min_distance, threshold_rel=0.001, exclude_border=24)
	if len(peaks) == 0:
		return np.zeros((0, 2), np.float32)
	vals = R[peaks[:, 0], peaks[:, 1]]
	order = np.argsort(-vals)[:4000]
	peaks, vals = peaks[order], vals[order]
	pts = peaks[:, ::-1].astype(np.float32)
	radius = np.full(len(pts), np.inf, np.float32)
	for s in range(0, len(pts), 512):
		block = pts[s:s + 512]
		d2 = ((block[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
		stronger = vals[None, :] * 0.9 > vals[s:s + 512, None]
		d2[~stronger] = np.inf
		radius[s:s + 512] = d2.min(1)
	pts = np.ascontiguousarray(pts[np.argsort(-radius)[:nbest]])
	if len(pts):
		crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
		pts = cv2.cornerSubPix(np.float32(gray), pts.reshape(-1, 1, 2), (3, 3), (-1, -1), crit).reshape(-1, 2)
	return pts


def describe(gray, pts, patches=(41, 121), size=8):
	"""
	Blurred patches subsampled to 8x8 and standardized, at two scales. The 41 px patch is the
	assignment's descriptor; the 121 px patch adds context that tells repeated corners apart.
	"""
	g = np.float32(gray)
	H, W = g.shape
	h = max(patches) // 2
	ok = (pts[:, 0] >= h) & (pts[:, 0] < W - h - 1) & (pts[:, 1] >= h) & (pts[:, 1] < H - h - 1)
	pts = pts[ok]
	blurred = {p: cv2.GaussianBlur(g, (0, 0), 2 * p / 41) for p in patches}
	desc = np.empty((len(pts), size * size * len(patches)), np.float32)
	for k, (x, y) in enumerate(pts.astype(int)):
		parts = []
		for p in patches:
			r = p // 2
			v = cv2.resize(blurred[p][y - r:y + r + 1, x - r:x + r + 1], (size, size), interpolation=cv2.INTER_AREA).ravel()
			parts.append((v - v.mean()) / (v.std() + 1e-6))
		desc[k] = np.concatenate(parts)
	return desc, pts


def match(d1, d2, ratio=0.75):
	"""Ratio test plus mutual uniqueness. Returns Mx2 index pairs."""
	if len(d1) < 2 or len(d2) < 2:
		return np.zeros((0, 2), int)
	d = (d1 ** 2).sum(1)[:, None] + (d2 ** 2).sum(1)[None, :] - 2 * d1 @ d2.T
	nn = np.argsort(d, 1)[:, :2]
	best = d[np.arange(len(d1)), nn[:, 0]]
	second = d[np.arange(len(d1)), nn[:, 1]]
	good = best < ratio * ratio * second
	back = d.argmin(0)
	mutual = back[nn[:, 0]] == np.arange(len(d1))
	idx = np.where(good & mutual)[0]
	return np.stack([idx, nn[idx, 0]], 1)


# --------------------------------------------------------------------------- geometry

def project(H, pts):
	p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
	return p[:, :2] / np.where(np.abs(p[:, 2:]) < 1e-12, 1e-12, p[:, 2:])


def _hartley(pts):
	"""Similarity that centres points and scales their mean distance to sqrt(2)."""
	c = pts.mean(0)
	dist = np.sqrt(((pts - c) ** 2).sum(1)).mean()
	s = np.sqrt(2) / max(float(dist), 1e-8)
	T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
	normed = (T @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
	return normed[:, :2], T


def dlt(p1, p2):
	"""Normalized DLT. Raw pixel coordinates make the SVD lose the homography."""
	p1n, T1 = _hartley(np.asarray(p1, np.float64))
	p2n, T2 = _hartley(np.asarray(p2, np.float64))
	A = []
	for (x, y), (u, v) in zip(p1n, p2n):
		A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
		A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
	Hn = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
	H = np.linalg.inv(T2) @ Hn @ T1
	return H / H[2, 2]


def ransac_homography(p1, p2, thresh=3.0, iters=3000, seed=0):
	"""RANSAC on 4-point homographies, refit on all inliers. Threshold is reprojection distance in px."""
	rng = np.random.default_rng(seed)
	n = len(p1)
	if n < 4:
		return None, np.zeros(n, bool)
	best = np.zeros(n, bool)
	needed, k = iters, 0
	while k < min(iters, needed):
		k += 1
		s = rng.choice(n, 4, replace=False)
		try:
			H = cv2.getPerspectiveTransform(p1[s].astype(np.float32), p2[s].astype(np.float32))
		except cv2.error:
			continue
		inl = np.linalg.norm(project(H, p1) - p2, axis=1) < thresh
		if inl.sum() > best.sum():
			best = inl
			w = inl.mean()
			needed = 50 if w > 0.99 else max(50, int(np.ceil(np.log(1e-3) / np.log(1 - w ** 4))))
	for _ in range(2):
		if best.sum() < 4:
			return None, best
		H = dlt(p1[best], p2[best])
		best = np.linalg.norm(project(H, p1) - p2, axis=1) < thresh
	return (H, best) if best.sum() >= 4 else (None, best)


def ransac_affine(p1, p2, thresh=3.0, iters=1000, seed=0):
	"""RANSAC on 3-point affine maps, for pairs whose matches are too clustered to pin down perspective."""
	rng = np.random.default_rng(seed)
	n = len(p1)
	if n < 3:
		return None, np.zeros(n, bool)
	X = np.hstack([p1, np.ones((n, 1))])
	best = np.zeros(n, bool)
	for _ in range(iters):
		s = rng.choice(n, 3, replace=False)
		try:
			A = cv2.getAffineTransform(p1[s].astype(np.float32), p2[s].astype(np.float32))
		except cv2.error:
			continue
		inl = np.linalg.norm(X @ A.T - p2, axis=1) < thresh
		if inl.sum() > best.sum():
			best = inl
	for _ in range(2):
		if best.sum() < 3:
			return None, best
		A = np.linalg.lstsq(X[best], p2[best], rcond=None)[0].T
		best = np.linalg.norm(X @ A.T - p2, axis=1) < thresh
	return np.vstack([A, [0, 0, 1]]), best


def plausible(H, w, h):
	"""Reject homographies that fold, flip or blow up the image."""
	if H is None or not np.all(np.isfinite(H)):
		return False
	c = project(H, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
	area = cv2.contourArea(c.astype(np.float32))
	if not (0.25 * w * h < area < 4 * w * h):
		return False
	return cv2.isContourConvex(c.astype(np.float32).reshape(-1, 1, 2))


def accept_pair(n_inliers, n_matches):
	"""Brown & Lowe image-match verification: n_i > 8 + 0.3 n_f, with a floor of 15 inliers."""
	return n_inliers >= 15 and n_inliers > 8 + 0.3 * n_matches


def focal_from_h(H):
	"""Focal length candidates from a homography between two rotated views (centered coordinates)."""
	h = (H / H[2, 2]).ravel()
	out = []
	d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
	v1 = -(h[0] * h[1] + h[3] * h[4]) / d1 if d1 else -1
	v2 = (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if d2 else -1
	if v1 < v2:
		v1, v2 = v2, v1
	f1 = np.sqrt(v1 if abs(d1) > abs(d2) else v2) if v1 > 0 and v2 > 0 else (np.sqrt(v1) if v1 > 0 else None)
	d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
	v1 = -h[2] * h[5] / d1 if d1 else -1
	v2 = (h[5] ** 2 - h[2] ** 2) / d2 if d2 else -1
	if v1 < v2:
		v1, v2 = v2, v1
	f0 = np.sqrt(v1 if abs(d1) > abs(d2) else v2) if v1 > 0 and v2 > 0 else (np.sqrt(v1) if v1 > 0 else None)
	return np.sqrt(f0 * f1) if f0 and f1 else None


def rodrigues(rv):
	th = np.linalg.norm(rv, axis=1)[:, None, None]
	k = rv / np.maximum(th[:, 0], 1e-12)
	Kx = np.zeros((len(rv), 3, 3))
	Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
	Kx = Kx - Kx.transpose(0, 2, 1)
	return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def to_rvec(R):
	return cv2.Rodrigues(R)[0].ravel()


def nearest_rotation(M):
	U, _, Vt = np.linalg.svd(M)
	R = U @ Vt
	return R if np.linalg.det(R) > 0 else U @ np.diag([1, 1, -1]) @ Vt


def push_pull_fill(img, valid):
	"""Extrapolate img into pixels where valid == 0 so pyramid blending sees no hard black border."""
	if valid.min() > 0:
		return img
	pyr = [(img * valid[..., None], valid)]
	while min(pyr[-1][1].shape) > 8:
		a, w = pyr[-1]
		pyr.append((cv2.pyrDown(a), cv2.pyrDown(w)))
	a, w = pyr[-1]
	filled = a / np.maximum(w, 1e-6)[..., None]
	for a, w in reversed(pyr[:-1]):
		up = cv2.pyrUp(filled, dstsize=w.shape[::-1])
		cur = a / np.maximum(w, 1e-6)[..., None]
		t = np.clip(w, 0, 1)[..., None]
		filled = t * cur + (1 - t) * up
	return np.where(valid[..., None] > 0, img, filled).astype(np.float32)


# --------------------------------------------------------------------------- pipeline

class Panorama:
	"""
	images:   list of BGR images (already at working resolution, same size)
	pairs:    list of (i, j) to try; default all pairs
	pairwise: optional callable (i, j) -> (H_ij, pts_i, pts_j) to supply homographies from another
	          estimator (the learned model); points are the correspondences used for bundle adjustment
	"""

	def __init__(self, images, log=print):
		self.images = images
		self.n = len(images)
		self.h, self.w = images[0].shape[:2]
		self.c = np.array([self.w / 2, self.h / 2])
		self.log = log
		self.edges = {}

	# -- pairwise ------------------------------------------------------------
	def detect(self, nbest=600, levels=4, step=2 ** 0.5):
		"""SIFT keypoints and descriptors. Harris helpers above stay available for the legacy path."""
		self.gray = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in self.images]
		sift = cv2.SIFT_create(nfeatures=4000)
		self.feats = []
		for g in self.gray:
			kps, desc = sift.detectAndCompute(g, None)
			if desc is None or len(kps) < 8:
				self.feats.append((np.zeros((0, 128), np.float32), np.zeros((0, 2), np.float32)))
			else:
				pts = np.float32([kp.pt for kp in kps])
				self.feats.append((desc.astype(np.float32), pts))

	def overlap_ncc(self, i, j, H):
		"""Gradient correlation of image i warped into image j. Near 1 when the overlap lines up."""
		if H is None or not plausible(H, self.w, self.h):
			return -1.0
		warp = cv2.warpPerspective(self.gray[i], H, (self.w, self.h))
		mask = cv2.warpPerspective(np.full((self.h, self.w), 255, np.uint8), H, (self.w, self.h)) > 0
		if mask.sum() < 800:
			return -1.0
		a = warp.astype(np.float32)
		b = self.gray[j].astype(np.float32)
		ga = cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))[mask]
		gb = cv2.magnitude(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))[mask]
		ga = ga - ga.mean()
		gb = gb - gb.mean()
		return float((ga * gb).sum() / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-6))

	def classical_pair(self, i, j):
		(d1, p1), (d2, p2) = self.feats[i], self.feats[j]
		m = match(d1, d2, ratio=0.8)
		if len(m) < 8:
			return None
		a, b = p1[m[:, 0]], p2[m[:, 1]]
		H, inl = ransac_homography(a, b)
		best = None
		if H is not None and plausible(H, self.w, self.h) and inl.sum() >= 20:
			best = (self.overlap_ncc(i, j, H), H, inl)
		# A close camera that also translates sees more than one plane. The largest
		# match set is often the background; refit the leftovers and keep the warp
		# whose gradients actually agree.
		if best is None or best[0] < 0.55:
			rest = ~inl if H is not None else np.ones(len(a), bool)
			if rest.sum() >= 20:
				H2, inl2 = ransac_homography(a[rest], b[rest])
				if H2 is not None and plausible(H2, self.w, self.h) and inl2.sum() >= 20:
					full = np.zeros(len(a), bool)
					full[np.flatnonzero(rest)[inl2]] = True
					ncc = self.overlap_ncc(i, j, H2)
					if best is None or ncc > best[0]:
						best = (ncc, H2, full)
		if best is None or best[0] < 0.35:
			return None
		ncc, H, inl = best
		return H, a[inl], b[inl], int(inl.sum()), len(m)

	def match_graph(self, pairs, pairwise=None):
		pairwise = pairwise or self.classical_pair
		for i, j in pairs:
			r = pairwise(i, j)
			if r is None:
				continue
			H, a, b, ni, nm = r
			self.edges[(i, j)] = (H, a, b, ni)
			self.log(f"  edge {i}-{j}: {ni}/{nm} inliers")
		self.log(f"{len(self.edges)} verified edges out of {len(pairs)} pairs")

	# -- global alignment ----------------------------------------------------
	def components(self):
		parent = list(range(self.n))

		def find(x):
			while parent[x] != x:
				parent[x] = parent[parent[x]]
				x = parent[x]
			return x

		for i, j in self.edges:
			parent[find(i)] = find(j)
		groups = {}
		for k in range(self.n):
			groups.setdefault(find(k), []).append(k)
		return sorted(groups.values(), key=len, reverse=True)

	def initialise(self, keep, focal=None):
		T = np.array([[1, 0, -self.c[0]], [0, 1, -self.c[1]], [0, 0, 1]])
		if focal is None:
			fs = []
			for (i, j), (H, *_rest) in self.edges.items():
				if i in keep and j in keep:
					f = focal_from_h(T @ H @ np.linalg.inv(T))
					if f and 0.3 * self.w < f < 5 * self.w:
						fs.append(f)
			self.f = float(np.median(fs)) if fs else 1.1 * max(self.w, self.h)
			self.log(f"focal estimate: {self.f:.1f} px from {len(fs)} homographies")
		else:
			self.f = focal
		K = np.array([[self.f, 0, 0], [0, self.f, 0], [0, 0, 1]])
		Ki = np.linalg.inv(K)

		# maximum spanning tree on inlier counts (Prim), rooted at the most central image
		adj = {k: [] for k in keep}
		for (i, j), (H, a, b, ni) in self.edges.items():
			if i in keep and j in keep:
				Hc = T @ H @ np.linalg.inv(T)
				adj[i].append((j, ni, Hc))
				adj[j].append((i, ni, np.linalg.inv(Hc)))

		def tree_from(root):
			C = {root: np.eye(3)}
			depth = {root: 0}
			frontier = [(ni, root, j, Hc) for j, ni, Hc in adj[root]]
			while frontier:
				frontier.sort(key=lambda e: -e[0])
				ni, p, ch, Hc = frontier.pop(0)
				if ch in C:
					continue
				M = Ki @ Hc @ K
				C[ch] = C[p] @ nearest_rotation(M / np.cbrt(np.linalg.det(M))).T
				depth[ch] = depth[p] + 1
				frontier += [(n2, ch, j2, H2) for j2, n2, H2 in adj[ch] if j2 not in C]
			return C, max(depth.values())

		root = min(keep, key=lambda r: tree_from(r)[1])
		self.C, d = tree_from(root)
		self.root = root
		self.focals = {k: self.f for k in self.C}
		self.log(f"reference image {root}, tree depth {d}")

	def bundle_adjust(self, max_pts=60):
		ids = sorted(self.C)
		pos = {k: n for n, k in enumerate(ids)}
		free = [k for k in ids if k != self.root]
		fpos = {k: n for n, k in enumerate(free)}
		I, J, A, B = [], [], [], []
		rng = np.random.default_rng(0)
		for (i, j), (H, a, b, ni) in self.edges.items():
			if i in pos and j in pos:
				s = rng.choice(len(a), min(len(a), max_pts), replace=False)
				I += [i] * len(s)
				J += [j] * len(s)
				A.append(a[s] - self.c)
				B.append(b[s] - self.c)
		I, J, A, B = np.array(I), np.array(J), np.vstack(A), np.vstack(B)

		def rots(p):
			R = {self.root: np.eye(3)}
			Rs = rodrigues(p[:-1].reshape(-1, 3))
			for k, n in fpos.items():
				R[k] = Rs[n]
			return R

		slot = {self.root: 0, **{k: n + 1 for k, n in fpos.items()}}
		sI, sJ = np.array([slot[i] for i in I]), np.array([slot[j] for j in J])

		def proj(Rall, f, src, dst, pts):
			ray = np.hstack([pts / f, np.ones((len(pts), 1))])
			w = np.einsum('nij,nj->ni', Rall[src], ray)
			c = np.einsum('nji,nj->ni', Rall[dst], w)
			return f * c[:, :2] / np.maximum(c[:, 2:], 1e-6)

		def res(p):
			Rall = np.concatenate([np.eye(3)[None], rodrigues(p[:-1].reshape(-1, 3))]) if free else np.eye(3)[None]
			f = p[-1]
			return np.concatenate([(proj(Rall, f, sI, sJ, A) - B).ravel(), (proj(Rall, f, sJ, sI, B) - A).ravel()])

		root_inv = self.C[self.root].T
		p0 = np.concatenate([np.concatenate([to_rvec(root_inv @ self.C[k]) for k in free]) if free else [], [self.f]])
		S = lil_matrix((4 * len(I), len(p0)), dtype=int)
		for side, (src, dst) in enumerate([(I, J), (J, I)]):
			base = side * 2 * len(I)
			for k in range(len(I)):
				for cam in (src[k], dst[k]):
					if cam in fpos:
						S[base + 2 * k:base + 2 * k + 2, 3 * fpos[cam]:3 * fpos[cam] + 3] = 1
				S[base + 2 * k:base + 2 * k + 2, -1] = 1
		before = np.sqrt(np.mean(res(p0) ** 2))
		sol = least_squares(res, p0, jac_sparsity=S, loss='huber', f_scale=2.0, x_scale='jac', max_nfev=200)
		after = np.sqrt(np.mean(res(sol.x) ** 2))
		R = rots(sol.x)
		self.C = {k: R[k] for k in ids}
		self.f = float(sol.x[-1])
		self.focals = {k: self.f for k in ids}
		r = np.abs(res(sol.x)).reshape(-1, 2)
		med = float(np.median(np.linalg.norm(r, axis=1)))
		self.log(f"bundle adjustment: RMS {before:.2f} -> {after:.2f} px over {len(I)} matches, "
				 f"median {med:.2f} px, focal {self.f:.1f}")
		return med

	def _sample_matches(self, max_pts):
		ids = set(self.C)
		I, J, A, B = [], [], [], []
		rng = np.random.default_rng(0)
		for (i, j), (H, a, b, ni) in self.edges.items():
			if i in ids and j in ids and len(a):
				s = rng.choice(len(a), min(len(a), max_pts), replace=False)
				I += [i] * len(s)
				J += [j] * len(s)
				A.append(a[s])
				B.append(b[s])
		return np.array(I), np.array(J), np.vstack(A), np.vstack(B)

	def pixel_median(self):
		"""Median reprojection error of the current rotations, using each camera's own focal length."""
		I, J, A, B = self._sample_matches(80)
		focals = getattr(self, 'focals', {})
		err = []
		for i, j, a, b in zip(I, J, A, B):
			fi = focals.get(i, self.f)
			fj = focals.get(j, self.f)
			ray = np.array([(a[0] - self.c[0]) / fi, (a[1] - self.c[1]) / fi, 1.0])
			world = self.C[i] @ ray
			cam = self.C[j].T @ world
			if cam[2] <= 1e-6:
				err.append(1e3)
				continue
			pred = np.array([fj * cam[0] / cam[2], fj * cam[1] / cam[2]]) + self.c
			err.append(np.linalg.norm(pred - b))
		return float(np.median(err)) if err else 1e3

	def ray_adjust(self, max_pts=80):
		"""
		Refine rotations and a focal length per camera by lining up matching rays.
		A single shared focal leaves translated indoor views a few pixels apart, which
		shows up as doubled edges after blending.
		"""
		ids = sorted(self.C)
		free = [k for k in ids if k != self.root]
		fpos = {k: n for n, k in enumerate(free)}
		findex = {k: n for n, k in enumerate(ids)}
		I, J, A, B = self._sample_matches(max_pts)
		nfree = len(free)
		p0 = np.concatenate([
			np.concatenate([to_rvec(self.C[self.root].T @ self.C[k]) for k in free]) if free else np.zeros(0),
			np.array([self.focals.get(k, self.f) for k in ids], np.float64),
		])

		def unpack(x):
			R = np.repeat(np.eye(3)[None], len(ids), 0)
			slot = {self.root: 0}
			if free:
				Rs = rodrigues(x[:3 * nfree].reshape(-1, 3))
				for k, n in fpos.items():
					R[n + 1] = Rs[n]
					slot[k] = n + 1
			else:
				slot = {self.root: 0}
			return R, x[3 * nfree:], slot

		def rays(pts, f):
			xy = (pts - self.c) / f[:, None]
			r = np.hstack([xy, np.ones((len(pts), 1))])
			return r / np.linalg.norm(r, axis=1, keepdims=True)

		sI = np.array([0 if i == self.root else fpos[i] + 1 for i in I])
		sJ = np.array([0 if j == self.root else fpos[j] + 1 for j in J])
		fI = np.array([findex[i] for i in I])
		fJ = np.array([findex[j] for j in J])

		def res(x):
			R, foc, _slot = unpack(x)
			wi = np.einsum('nij,nj->ni', R[sI], rays(A, foc[fI]))
			wj = np.einsum('nij,nj->ni', R[sJ], rays(B, foc[fJ]))
			prior = (foc - self.f) / max(self.f, 1.0) * 0.02
			return np.concatenate([(wi - wj).ravel(), prior])

		S = lil_matrix((3 * len(I) + len(ids), len(p0)), dtype=int)
		for k in range(len(I)):
			for cam in (I[k], J[k]):
				if cam in fpos:
					S[3 * k:3 * k + 3, 3 * fpos[cam]:3 * fpos[cam] + 3] = 1
			S[3 * k:3 * k + 3, 3 * nfree + findex[I[k]]] = 1
			S[3 * k:3 * k + 3, 3 * nfree + findex[J[k]]] = 1
		for n in range(len(ids)):
			S[3 * len(I) + n, 3 * nfree + n] = 1

		lo = np.concatenate([np.full(3 * nfree, -np.inf), np.full(len(ids), 0.3 * max(self.w, self.h))])
		hi = np.concatenate([np.full(3 * nfree, np.inf), np.full(len(ids), 5.0 * max(self.w, self.h))])
		before = self.pixel_median()
		sol = least_squares(res, p0, jac_sparsity=S, bounds=(lo, hi), loss='huber', f_scale=0.01,
							x_scale='jac', max_nfev=60)
		R, foc, slot = unpack(sol.x)
		saved_C, saved_f, saved_foc = dict(self.C), self.f, dict(self.focals)
		self.C = {k: R[slot[k]] for k in ids}
		self.focals = {k: float(foc[findex[k]]) for k in ids}
		self.f = float(np.median(list(self.focals.values())))
		after = self.pixel_median()
		if after > before:
			self.C, self.f, self.focals = saved_C, saved_f, saved_foc
			self.log(f"ray adjustment kept previous alignment, median {before:.2f} px")
			return before
		self.log(f"ray adjustment: median {before:.2f} -> {after:.2f} px, "
				 f"focal {min(self.focals.values()):.1f}-{max(self.focals.values()):.1f}")
		return after

	def planar_adjust(self, max_pts=60):
		"""Map every image onto the reference image's plane; refine all homographies jointly."""
		ids = sorted(self.C)
		adj = {k: [] for k in ids}
		for (i, j), (H, a, b, ni) in self.edges.items():
			if i in adj and j in adj:
				adj[i].append((j, ni, H))
				adj[j].append((i, ni, np.linalg.inv(H)))
		G = {self.root: np.eye(3)}
		frontier = [(ni, self.root, j, H) for j, ni, H in adj[self.root]]
		while frontier:
			frontier.sort(key=lambda e: -e[0])
			ni, p, ch, H = frontier.pop(0)
			if ch in G:
				continue
			G[ch] = G[p] @ np.linalg.inv(H)
			G[ch] /= G[ch][2, 2]
			frontier += [(n2, ch, j2, H2) for j2, n2, H2 in adj[ch] if j2 not in G]
		free = [k for k in ids if k != self.root]
		fpos = {k: n for n, k in enumerate(free)}
		I, J, A, B = [], [], [], []
		rng = np.random.default_rng(0)
		for (i, j), (H, a, b, ni) in self.edges.items():
			if i in G and j in G:
				s = rng.choice(len(a), min(len(a), max_pts), replace=False)
				I += [i] * len(s)
				J += [j] * len(s)
				A.append(a[s])
				B.append(b[s])
		I, J, A, B = np.array(I), np.array(J), np.vstack(A), np.vstack(B)
		# normalise coordinates so the 8 parameters are well conditioned
		N = np.array([[2 / self.w, 0, -1], [0, 2 / self.w, -self.h / self.w], [0, 0, 1]])
		Ni = np.linalg.inv(N)

		def mats(p):
			M = {self.root: np.eye(3)}
			for k, n in fpos.items():
				M[k] = np.append(p[8 * n:8 * n + 8], 1).reshape(3, 3)
			return M

		# slot 0 is the fixed reference, slot n + 1 is free image n
		slot = {self.root: 0, **{k: n + 1 for k, n in fpos.items()}}
		sI, sJ = np.array([slot[i] for i in I]), np.array([slot[j] for j in J])
		An = (np.hstack([A, np.ones((len(A), 1))]) @ N.T)
		Bn = (np.hstack([B, np.ones((len(B), 1))]) @ N.T)

		def res(p):
			M = np.concatenate([np.eye(3).reshape(1, 9), np.hstack([p.reshape(-1, 8), np.ones((len(free), 1))])]).reshape(-1, 3, 3)
			ha = np.einsum('nij,nj->ni', M[sI], An)
			hb = np.einsum('nij,nj->ni', M[sJ], Bn)
			return ((ha[:, :2] / ha[:, 2:] - hb[:, :2] / hb[:, 2:]) * self.w / 2).ravel()

		p0 = np.concatenate([((N @ G[k] @ Ni) / (N @ G[k] @ Ni)[2, 2]).ravel()[:8] for k in free])
		S = lil_matrix((2 * len(I), len(p0)), dtype=int)
		for k in range(len(I)):
			for cam in (I[k], J[k]):
				if cam in fpos:
					S[2 * k:2 * k + 2, 8 * fpos[cam]:8 * fpos[cam] + 8] = 1
		before = np.sqrt(np.mean(res(p0) ** 2))
		sol = least_squares(res, p0, jac_sparsity=S, loss='huber', f_scale=2.0, x_scale='jac', max_nfev=200)
		r = res(sol.x).reshape(-1, 2)
		M = mats(sol.x)
		self.G = {k: Ni @ M[k] @ N for k in ids}
		med = float(np.median(np.linalg.norm(r, axis=1)))
		self.log(f"planar adjustment: RMS {before:.2f} -> {np.sqrt(np.mean(r ** 2)):.2f} px, median {med:.2f} px")
		return med

	def wave_correct(self):
		ids = list(self.C)
		X = sum(np.outer(self.C[k][:, 0], self.C[k][:, 0]) for k in ids)
		up = np.linalg.eigh(X)[1][:, 0]
		zsum = sum(self.C[k][:, 2] for k in ids)
		if up @ sum(self.C[k][:, 1] for k in ids) < 0:
			up = -up
		x = np.cross(up, zsum)
		x /= np.linalg.norm(x)
		z = np.cross(x, up)
		W = np.stack([x, up, z])
		self.C = {k: W @ self.C[k] for k in ids}

	def orient_sphere(self):
		"""
		Spherical longitude stretches without limit near the pole. A tilt that looks steeply up,
		as in the opening of the tower video, otherwise unwraps into a wide melted strip.
		When any camera looks close to the pole, rotate the sphere so the mean view lies on the
		equator. The later upright rotation puts scene-up back toward the top of the image.
		"""
		self.sphere_from_world = None
		up = np.array([0.0, 1.0, 0.0])
		forwards = np.stack([self.C[k][:, 2] for k in self.C])
		if np.max(np.abs(forwards @ up)) < 0.82:
			return
		mean_f = forwards.mean(axis=0)
		norm = np.linalg.norm(mean_f)
		if norm < 1e-8:
			return
		z = mean_f / norm
		x = np.cross(up, z)
		if np.linalg.norm(x) < 1e-6:
			x = np.array([1.0, 0.0, 0.0])
		x /= np.linalg.norm(x)
		y = np.cross(z, x)
		y /= np.linalg.norm(y)
		R = np.stack([x, y, z])
		self.C = {k: R @ self.C[k] for k in self.C}
		self.sphere_from_world = R
		self.log("recentered spherical projection away from the pole")

	def upright_pano(self, pano):
		"""Rotate a recentered spherical panorama so the scene up direction points upward."""
		if getattr(self, 'sphere_from_world', None) is None or not hasattr(self, 'canvas_lo'):
			return pano
		# Wave correction puts camera +Y, which points down the image, onto world +Y.
		up = self.sphere_from_world @ np.array([0.0, -1.0, 0.0])
		z = np.array([0.0, 0.0, 1.0])
		step = z + 0.08 * up
		step /= np.linalg.norm(step)
		p0 = self._dirs_to_canvas(z) - self.canvas_lo
		p1 = self._dirs_to_canvas(step) - self.canvas_lo
		vec = p1 - p0
		if np.linalg.norm(vec) < 1e-3:
			return pano
		# Image y grows downward. A zero angle means the up step already points toward the top.
		ang = np.degrees(np.arctan2(vec[0], -vec[1]))
		if abs(ang) < 0.4:
			return pano
		h, w = pano.shape[:2]
		# Positive OpenCV angles are counter-clockwise, which cancels a clockwise lean of scene-up.
		M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
		cos, sin = abs(M[0, 0]), abs(M[0, 1])
		nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
		M[0, 2] += nw / 2.0 - w / 2.0
		M[1, 2] += nh / 2.0 - h / 2.0
		rotated = cv2.warpAffine(pano, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
		cover = cv2.warpAffine(self.coverage.astype(np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST,
							   borderMode=cv2.BORDER_CONSTANT)
		self.coverage = cover > 0
		self.log(f"upright rotation {ang:.1f} deg")
		return rotated

	# -- compositing ---------------------------------------------------------
	def _dirs_to_canvas(self, d):
		th = np.arctan2(d[..., 0], d[..., 2])
		ph = np.arcsin(np.clip(d[..., 1] / np.linalg.norm(d, axis=-1), -1, 1))
		return np.stack([th, ph], -1) * self.s

	def warp_planar(self, limit=9000):
		corners = np.float32([[0, 0], [self.w, 0], [self.w, self.h], [0, self.h]])
		boxes = {k: (project(G, corners).min(0), project(G, corners).max(0)) for k, G in self.G.items()}
		lo = np.min([v[0] for v in boxes.values()], 0)
		hi = np.max([v[1] for v in boxes.values()], 0)
		if np.any(hi - lo > limit):
			return False
		L = 5
		size = np.ceil((hi - lo + 2) / 2 ** L).astype(int) * 2 ** L
		self.canvas = (int(size[0]), int(size[1]))
		self.log(f"planar canvas {self.canvas[0]} x {self.canvas[1]}")
		self.warped = {}
		for k, G in self.G.items():
			x0, y0 = np.floor(boxes[k][0] - lo).astype(int)
			x1, y1 = np.ceil(boxes[k][1] - lo).astype(int) + 1
			T = np.array([[1, 0, -lo[0] - x0], [0, 1, -lo[1] - y0], [0, 0, 1]]) @ G
			img = cv2.warpPerspective(self.images[k], T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
			m = cv2.warpPerspective(np.full((self.h, self.w), 255, np.uint8), T, (x1 - x0, y1 - y0),
									flags=cv2.INTER_NEAREST)
			self.warped[k] = (x0, y0, img, cv2.erode(m, np.ones((3, 3), np.uint8)))
		return True

	def warp_all(self, scale=1.0):
		self.s = self.f * scale
		focals = getattr(self, 'focals', {})
		b = np.concatenate([np.stack([np.linspace(0, self.w, 60), np.zeros(60)], 1),
							np.stack([np.linspace(0, self.w, 60), np.full(60, self.h)], 1),
							np.stack([np.zeros(60), np.linspace(0, self.h, 60)], 1),
							np.stack([np.full(60, self.w), np.linspace(0, self.h, 60)], 1)]) - self.c
		boxes = {}
		for k, R in self.C.items():
			fk = focals.get(k, self.f)
			d = np.hstack([b / fk, np.ones((len(b), 1))]) @ R.T
			uv = self._dirs_to_canvas(d)
			boxes[k] = (uv.min(0), uv.max(0))
		lo = np.min([v[0] for v in boxes.values()], 0)
		hi = np.max([v[1] for v in boxes.values()], 0)
		self.canvas_lo = lo
		L = 5
		size = np.ceil((hi - lo + 2) / 2 ** L).astype(int) * 2 ** L
		self.canvas = (int(size[0]), int(size[1]))
		self.log(f"canvas {self.canvas[0]} x {self.canvas[1]}")
		self.warped = {}
		for k, R in self.C.items():
			fk = focals.get(k, self.f)
			x0, y0 = np.floor(boxes[k][0] - lo).astype(int)
			x1, y1 = np.ceil(boxes[k][1] - lo).astype(int) + 1
			u, v = np.meshgrid(np.arange(x0, x1) + lo[0], np.arange(y0, y1) + lo[1])
			th, ph = u / self.s, v / self.s
			d = np.stack([np.sin(th) * np.cos(ph), np.sin(ph), np.cos(th) * np.cos(ph)], -1)
			cam = d @ R
			ok = cam[..., 2] > 1e-3
			z = np.where(ok, cam[..., 2], 1)
			mx = np.float32(np.where(ok, fk * cam[..., 0] / z + self.c[0], -1))
			my = np.float32(np.where(ok, fk * cam[..., 1] / z + self.c[1], -1))
			img = cv2.remap(self.images[k], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
			m = cv2.remap(np.full((self.h, self.w), 255, np.uint8), mx, my, cv2.INTER_NEAREST,
						  borderMode=cv2.BORDER_CONSTANT)
			m = cv2.erode(m, np.ones((3, 3), np.uint8))
			self.warped[k] = (x0, y0, img, m)

	def gain_compensate(self, sn=10.0, sg=0.1):
		ids = list(self.warped)
		idx = {k: n for n, k in enumerate(ids)}
		A = np.zeros((len(ids), len(ids)))
		bvec = np.zeros(len(ids))
		for a in range(len(ids)):
			xa, ya, ia, ma = self.warped[ids[a]]
			for c in range(a + 1, len(ids)):
				xc, yc, ic, mc = self.warped[ids[c]]
				X0, Y0 = max(xa, xc), max(ya, yc)
				X1, Y1 = min(xa + ia.shape[1], xc + ic.shape[1]), min(ya + ia.shape[0], yc + ic.shape[0])
				if X1 <= X0 or Y1 <= Y0:
					continue
				sa = (slice(Y0 - ya, Y1 - ya), slice(X0 - xa, X1 - xa))
				sc = (slice(Y0 - yc, Y1 - yc), slice(X0 - xc, X1 - xc))
				ov = (ma[sa] > 0) & (mc[sc] > 0)
				N = ov.sum()
				if N < 100:
					continue
				Ia = cv2.cvtColor(ia[sa], cv2.COLOR_BGR2GRAY)[ov].mean()
				Ic = cv2.cvtColor(ic[sc], cv2.COLOR_BGR2GRAY)[ov].mean()
				i, j = a, c
				A[i, i] += N * (Ia * Ia / sn ** 2 + 1 / sg ** 2)
				A[j, j] += N * (Ic * Ic / sn ** 2 + 1 / sg ** 2)
				A[i, j] -= N * Ia * Ic / sn ** 2
				A[j, i] -= N * Ia * Ic / sn ** 2
				bvec[i] += N / sg ** 2
				bvec[j] += N / sg ** 2
		for k in range(len(ids)):
			if A[k, k] == 0:
				A[k, k], bvec[k] = 1, 1
		g = np.linalg.solve(A, bvec)
		self.log(f"gains {g.min():.3f} - {g.max():.3f}")
		for k in ids:
			x, y, im, m = self.warped[k]
			self.warped[k] = (x, y, np.clip(im.astype(np.float32) * g[idx[k]], 0, 255).astype(np.uint8), m)

	def blend(self, levels=5):
		W, H = self.canvas
		best = np.zeros((H, W), np.float32)
		label = np.full((H, W), -1, np.int32)
		for k, (x, y, im, m) in self.warped.items():
			wgt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
			sl = (slice(y, y + m.shape[0]), slice(x, x + m.shape[1]))
			better = wgt > best[sl]
			best[sl][better] = wgt[better]
			label[sl][better] = k
		pad = 2 ** levels * 2
		acc = [np.zeros((H >> l, W >> l, 3), np.float32) for l in range(levels + 1)]
		wacc = [np.zeros((H >> l, W >> l), np.float32) for l in range(levels + 1)]
		step = 2 ** levels
		for k, (x, y, im, m) in self.warped.items():
			X0 = max(0, (x - pad) // step * step)
			Y0 = max(0, (y - pad) // step * step)
			X1 = min(W, -(-(x + m.shape[1] + pad) // step) * step)
			Y1 = min(H, -(-(y + m.shape[0] + pad) // step) * step)
			roi = np.zeros((Y1 - Y0, X1 - X0, 3), np.float32)
			valid = np.zeros((Y1 - Y0, X1 - X0), np.float32)
			roi[y - Y0:y - Y0 + m.shape[0], x - X0:x - X0 + m.shape[1]] = im
			valid[y - Y0:y - Y0 + m.shape[0], x - X0:x - X0 + m.shape[1]] = cv2.erode((m > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
			roi = push_pull_fill(roi, valid)
			wmask = (label[Y0:Y1, X0:X1] == k).astype(np.float32)
			gp = [roi]
			for _ in range(levels):
				gp.append(cv2.pyrDown(gp[-1]))
			lp = [gp[l] - cv2.pyrUp(gp[l + 1], dstsize=gp[l].shape[1::-1]) for l in range(levels)] + [gp[-1]]
			gm = [wmask]
			for _ in range(levels):
				gm.append(cv2.pyrDown(gm[-1]))
			for l in range(levels + 1):
				ys, xs = Y0 >> l, X0 >> l
				hh, ww = gm[l].shape
				acc[l][ys:ys + hh, xs:xs + ww] += lp[l] * gm[l][..., None]
				wacc[l][ys:ys + hh, xs:xs + ww] += gm[l]
		bands = [acc[l] / np.maximum(wacc[l], 1e-6)[..., None] for l in range(levels + 1)]
		out = bands[-1]
		for l in range(levels - 1, -1, -1):
			out = cv2.pyrUp(out, dstsize=bands[l].shape[1::-1]) + bands[l]
		cover = label >= 0
		out[~cover] = 0
		self.coverage = cover
		return np.clip(out, 0, 255).astype(np.uint8)

	def crop(self, pano, min_fill=0.995):
		m = self.coverage
		ys, xs = np.where(m)
		y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
		while y1 - y0 > 10 and x1 - x0 > 10:
			sub = m[y0:y1, x0:x1]
			sides = {'t': sub[0].mean(), 'b': sub[-1].mean(), 'l': sub[:, 0].mean(), 'r': sub[:, -1].mean()}
			side = min(sides, key=sides.get)
			if sides[side] >= min_fill:
				break
			if side == 't': y0 += 1
			elif side == 'b': y1 -= 1
			elif side == 'l': x0 += 1
			else: x1 -= 1
		self.crop_box = (x0, y0, x1, y1)
		return pano[y0:y1, x0:x1]

	def run(self, pairs=None, pairwise=None):
		if pairwise is None:
			self.detect()
		pairs = pairs if pairs is not None else [(i, j) for i in range(self.n) for j in range(i + 1, self.n)]
		self.match_graph(pairs, pairwise)
		comps = self.components()
		keep = comps[0]
		if len(keep) < 2:
			raise RuntimeError("no two images could be matched")
		dropped = [k for k in range(self.n) if k not in keep]
		if dropped:
			self.log(f"dropping images with no verified match to the main group: {dropped}")
		self.used, self.dropped = sorted(keep), dropped
		self.initialise(set(keep))
		rot = self.bundle_adjust()
		f0, best = self.f, (rot, self.C, self.f, self.root)
		for mult in (0.7, 1.4, 0.5):
			if best[0] < 1.5:
				break
			self.log(f"restarting rotation adjustment from focal {f0 * mult:.0f} px")
			self.initialise(set(keep), focal=f0 * mult)
			r = self.bundle_adjust()
			if r < best[0]:
				best = (r, self.C, self.f, self.root)
		rot, self.C, self.f, self.root = best
		self.focals = {k: self.f for k in self.C}
		self.mode = 'spherical'
		if rot > 2.0:
			planar = self.planar_adjust()
			if planar < 0.7 * rot and self.warp_planar():
				self.mode = 'planar'
		if self.mode == 'spherical':
			self.ray_adjust()
		self.log(f"projection: {self.mode}")
		if self.mode == 'spherical':
			self.wave_correct()
			self.orient_sphere()
			self.warp_all()
		self.gain_compensate()
		pano = self.blend()
		if self.mode == 'spherical':
			pano = self.upright_pano(pano)
		return pano, self.crop(pano)


def sequential_pairs(n, window):
	return [(i, j) for i in range(n) for j in range(i + 1, min(n, i + window + 1))]

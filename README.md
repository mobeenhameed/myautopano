# MyAutoPano

Panorama stitching with classical feature matching and learned homography estimation. Both phases align partially overlapping images before warping and blending them into one canvas.

![Learned homography: original patch, warped patch with ground-truth corners in blue, and network-predicted corners in red](docs/portfolio/myautopano-predictions.png)

*Supervised model on synthetic test pairs. Each row shows the original patch, the warped patch with its ground-truth corners in blue, and the corners predicted by the network in red. These two examples have errors of 3.88 px and 6.91 px, close to the test-set median.*

## Results

The stitched panoramas below were produced from the course still sets and from three video frame sequences. Images were scaled so the longer side is at most 1000 px. Classical runs use SIFT matches, a homography graph, bundle adjustment, and multi-band blending. Learned runs start from the supervised checkpoint and keep a classical pair when its overlap is stronger.

### Video

Classical stitching used every frame: Unity Hall 21/21, trees 40/40, and the tower 59/59.

![Classical panorama of Unity Hall from 21 video frames](docs/portfolio/pano-classical-unity-hall.jpg)

*Classical Unity Hall, 21 frames.*

![Classical panorama of trees and a brick building from 40 video frames](docs/portfolio/pano-classical-trees.jpg)

*Classical trees sequence, 40 frames.*

![Classical panorama of a brick tower and steeple from 59 video frames](docs/portfolio/pano-classical-tower.jpg)

*Classical tower sequence, 59 frames. The opening frames look steeply upward, so the sphere is recentered before the crop.*

The learned path used `sup_epoch58.ckpt`. It also used every frame. On this checkpoint, many pairs were replaced by the classical estimate: 34 of 105 Unity Hall pairs, 106 of 219 trees pairs, and 238 of 333 tower pairs.

![Learned panorama of Unity Hall from 21 video frames](docs/portfolio/pano-learned-unity-hall.jpg)

*Learned Unity Hall, 21 frames.*

![Learned panorama of trees and a brick building from 40 video frames](docs/portfolio/pano-learned-trees.jpg)

*Learned trees sequence, 40 frames.*

![Learned panorama of a brick tower and steeple from 59 video frames](docs/portfolio/pano-learned-tower.jpg)

*Learned tower sequence, 59 frames, after the pairwise refit and classical fallback.*

### Still sets

![Classical panorama of Test Set 1, a chessboard](docs/portfolio/pano-testset1.png)

*Test Set 1, 4/4 images, planar projection.*

![Classical panorama of Test Set 2, an office with a whiteboard](docs/portfolio/pano-testset2.png)

*Test Set 2, 9/9 images.*

![Classical panorama of Test Set 3, a hallway](docs/portfolio/pano-testset3.png)

*Test Set 3, 3/3 images.*

![Classical panorama of Test Set 4, an office desk and shelves](docs/portfolio/pano-testset4.png)

*Test Set 4, 3/5 images. The hallway frame and the chessboard frame do not match the office scene, so they were left out.*

![Classical panorama of Train Set 1, a columned building and statue](docs/portfolio/pano-trainset1.png)

*Train Set 1, 3/3 images.*

![Classical panorama of Train Set 2, a rock face](docs/portfolio/pano-trainset2.png)

*Train Set 2, 3/3 images.*

![Classical panorama of Train Set 3, a lab with a robot](docs/portfolio/pano-trainset3.png)

*Train Set 3, 8/8 images. A planar warp of this set produced an unusable canvas, so the saved result is the spherical panorama.*

The figures above are in [`docs/portfolio`](docs/portfolio). Local copies of the same panoramas are also written under `Phase1/Code/Output` and `Phase2/Code/Output`.

### Homography error

The learned models predict the displacement of a patch's four corners, which defines the homography. Error is the mean distance between predicted and true corners.

| Model | Test pairs | Mean error | Median | 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| Supervised | 9,980 | 6.30 px | 5.60 px | 10.35 px |
| Unsupervised (photometric loss) | 998 | 5.52 px | 4.74 px | 10.14 px |

89% of the unsupervised predictions are within 10 px. The two models were evaluated on test sets of different sizes, so the comparison is indicative. Full statistics and plots are in [`Reports`](Phase2/Code/Reports) and [`Reports_Unsupervised`](Phase2/Code/Reports_Unsupervised).

## Approaches

| Approach | What it does |
| --- | --- |
| [Classical stitching](Phase1/Code/Wrapper.py) | Detects SIFT features, matches them, estimates pairwise homographies with RANSAC, aligns the cameras jointly, then warps and multi-band blends the inputs |
| [Learned stitching](Phase2/Code/Wrapper.py) | Uses the supervised or unsupervised network to propose a pairwise homography, refits that homography on the matched points, and falls back to the classical pair when the overlap is weak |

## Run

Install [the listed dependencies](requirements.txt). The classical example uses the course directory layout under `Phase1/Data`:

```sh
python Phase1/Code/Wrapper.py --mode test --set 1
```

To stitch a folder of video frames:

```sh
python Phase1/Code/Wrapper.py --input_folder path/to/frames --output path/to/output
```

For learned stitching, supply overlapping inputs and a checkpoint that matches the selected mode:

```sh
python Phase2/Code/Wrapper.py --mode supervised --ModelPath path/to/checkpoint --input_folder path/to/images --output_folder panorama-output --stitch_mode global
```

The panoramas above used `sup_epoch58.ckpt`. The default path `Checkpoints/140model.ckpt` is not included in this repository. A clean training run has not been repeated. See the [archived setup notes](docs/upstream-readme.md) and the [learned wrapper](Phase2/Code/Wrapper.py) for the data layout and options.

## Credits

Team project by Mobeen Hameed and Lev Giffune.

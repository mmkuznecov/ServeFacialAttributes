# Original model references

These are the historical TorchServe model descriptions. The current API returns per-face results and single-channel PNG class maps. See the [registry](../models/registry.yaml) for paths, crops, versions and dependencies.

The table below summarizes the currently implemented models in the service:

| Model Name | Model Type | Output Description | Additional Info |
|-----------------|-----------------|--------------------------------------------------------------------------------------------------------|-----------------|
| `beard` | Classification | Probabilities for beard presence: `no_beard`, `beard` | Binary classifier trained on [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) to detect facial hair presence. |
| `baldness` | Classification | Probabilities for baldness: `not_bald`, `bald` | Binary classifier trained on [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) for baldness detection. |
| `gender` | Classification | Probabilities for gender: `Female`, `Male` | Binary classifier trained on [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and [FairFace](https://github.com/joojs/fairface) for gender classification. |
| `glasses` | Classification | Probabilities for glasses presence: `no_glasses`, `glasses` | Binary classifier trained on [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and [Glasses or No Glasses](https://www.kaggle.com/datasets/jeffheaton/glasses-or-no-glasses) for glasses detection. |
| `happiness` | Classification | Probabilities for happiness: `not_happy`, `happy` | Binary classifier trained on [FER2013](https://paperswithcode.com/dataset/fer2013) and [AffectNet](https://www.kaggle.com/datasets/noamsegal/affectnet-training-data) for happiness detection. |
| `emotions` | Classification | Probabilities for emotions: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise` | Multiclass classifier trained on [FER2013](https://paperswithcode.com/dataset/fer2013) and [AffectNet](https://www.kaggle.com/datasets/noamsegal/affectnet-training-data) for emotion classification. |
| `face_detection` | Detection | Bounding boxes for detected faces | YOLOv8-nano model for face detection. Model available [here](https://drive.usercontent.google.com/download?id=1qcr9DbgsX3ryrz2uU8w4Xm3cOrRywXqb&export=download&authuser=0). |
| `headpose` | Regression | Yaw, pitch, and roll angles of the head | Regression model [6DRepNet360](https://github.com/thohemp/6DRepNet360) for head pose estimation. |
| `ita` | Calculation | Individual Typology Angle (ITA) value | Calculator for [Individual Typology Angle](https://ieeexplore.ieee.org/document/1038016). |
| `race` | Classification | Probabilities for race: `Black`, `East Asian`, `Indian`, `Latino_Hispanic`, `Middle Eastern`, `Southeast Asian`, `White` | Multiclass classifier trained on [FairFace](https://github.com/joojs/fairface) for race classification. |
| `age` | Regression | Estimated age in years | MiVOLO regression model built upon [MiVOLO](https://github.com/WildChlamydia/MiVOLO) project for age estimation. |
| `dlib_face_segmentation` | Segmentation | Base64-encoded segmentation mask | The "classical" approach, built upon [dlib facial landmarks predictor with 81 points](https://github.com/codeniko/shape_predictor_81_face_landmarks), which uses cropping for segmentation. |
| `deeplab_face_segmentation` | Segmentation | Base64-encoded segmentation mask | The advanced approach, utilizing the DeepLabV3Plus architecture, trained on the [CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) dataset for enhanced performance. |
| `apparent_skincolor`  | Calculation    | Luminance (lum), hue, luminance standard deviation (lum_std), hue standard deviation (hue_std), a* values, b* values | Face skin color evaluator built using the method provided in [Beyond Skin Tone: A Multidimensional Measure of Apparent Skin Color](https://arxiv.org/abs/2309.05148) paper. |
| `arcface` | Face Recognition | 512-dimensional face embedding vector | [ArcFace](https://arxiv.org/abs/1801.07698) model for face recognition, built upon the PyTorch implementation. Can be used for face verification and identification tasks. |

## Verified downloads

The [registry](../models/registry.yaml) pins the six tested downloads by SHA-256. Public model files are external dependencies. Check their provenance and usage conditions before deployment. The original SberCloud host failed DNS resolution during testing. The historic files were unavailable for a byte-for-byte comparison.

| Registry entry | Source and verification |
|---|---|
| `yunet` | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), March 2023 ONNX detector |
| `dlib_face_segmentation` | [81-point predictor](https://github.com/codeniko/shape_predictor_81_face_landmarks) |
| `face_detection` | [Public YOLOv8n-face link from this repository](https://drive.google.com/file/d/1qcr9DbgsX3ryrz2uU8w4Xm3cOrRywXqb/view), five points per face |
| `age` | [MiVOLO model table](https://github.com/WildChlamydia/MiVOLO), face-only UTKFace age regression checkpoint 4.23. The file stores 21, 60 and 40.5 for its output scaling. Age is a model estimate. |
| `headpose` | [6DRepNet360 Full Rotation](https://github.com/thohemp/6DRepNet360), 300W-LP and Panoptic variant from the [Exordium mirror](https://huggingface.co/fodorad/exordium-weights/blob/37030af1a24b4e4906476b410c6ee018b4351f27/README.md). Review the research-use note on the model card. |
| `arcface` | [ResNet18 checkpoint mirror linked from the upstream repository](https://github.com/ronghuaiyang/arcface-pytorch/issues/42). The adapter follows the [grayscale normalization](https://github.com/ronghuaiyang/arcface-pytorch/blob/master/test.py) and returns one 512-dimensional vector per aligned crop. Recompute stored vectors before comparing across preprocessing versions. |

The remaining files are listed under `weights` for `beard`, `baldness`, `glasses`, `happiness`, `emotions`, `gender`, `race` and `deeplab_face_segmentation`. Matching class order, preprocessing and checkpoint architecture matter. The model integration tests check shapes, outputs and errors. They do not establish predictive accuracy.

## Historical download metadata

These short URLs came from the original per-model YAML files. Their contents are unverified. The downloader ignores these values. Supply trusted local files or a pinned HTTPS URL and SHA-256 in the registry.

| Directory | Historical URL | Original device preference |
|---|---|---|
| `age` | `https://sc.link/N6bcq` | cuda |
| `arcface` | `https://sc.link/2Y5o8` | cuda |
| `baldness` | `https://sc.link/nkRS1` | cuda |
| `beard` | `https://sc.link/rcSlI` | cuda |
| `deeplabv3_face` | `https://sc.link/QHIPN` | cuda |
| `dlib` | `https://sc.link/nIiMw` | cpu |
| `emotions` | `https://sc.link/OFYFc` | cuda |
| `face_detection` | `https://sc.link/Z9ZyJ` | cpu |
| `gender` | `https://sc.link/DoP3G` | cuda |
| `glasses` | `https://sc.link/x1dH4` | cuda |
| `happiness` | `https://sc.link/XtepI` | cuda |
| `headpose` | `https://sc.link/3jwoQ` | cuda |
| `race` | `https://sc.link/TqK3j` | cuda |

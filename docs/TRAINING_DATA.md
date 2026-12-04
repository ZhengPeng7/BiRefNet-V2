# Training Data of BiRefNet-V2

What a segmentation model has seen decides where its numbers can be trusted and what it may be used for. This document states what each family of BiRefNet-V2 weights is trained on, how the data for the general-use weights is filtered, which test sets stay valid for which model, and what the dataset terms imply.

- [1. Two families of weights](#1-two-families-of-weights)
- [2. Benchmark models](#2-benchmark-models)
- [3. General-use models](#3-general-use-models)
- [4. Which test sets are valid for which model](#4-which-test-sets-are-valid-for-which-model)
- [5. Licensing](#5-licensing)
- [6. Training on your own data](#6-training-on-your-own-data)

> **Status.** What is released now is the academic side: the benchmark models of Section 2. The general-use weights of Section 3 are **not trained yet**. Their dataset pool and the filtering of its newly collected part are settled as described below (the same filtering may later be extended to the datasets inherited from BiRefNet), but training on a pool of this size needs more GPU resources than we currently have; the final training lists will be frozen and published together with the weights. If you are interested in cooperating on this, please contact zhengpeng0108@gmail.com.


## 1. Two families of weights

| Family | Purpose | Trained on |
| :-- | :-- | :-- |
| **Benchmark models** | Fair comparison with other methods in the paper | The official training split of one task, nothing else |
| **General-use models** *(not trained yet, see Status)* | Background removal and matting in real applications | A large pool merged from many datasets, test sets of some benchmarks included |

The two families answer different questions and must not be mixed up: a benchmark model shows what the architecture does under a standard protocol; a general-use model is meant to work on arbitrary images, and its training pool deliberately gives up some benchmarks as test sets (Section 4).


## 2. Benchmark models

Each model follows the standard protocol of its task. The names in the last two columns are the dataset folders the code expects (see the README for the folder layout).

| Task | Training sets | Folders (`training_set` in `configs/task.py`) | Test sets |
| :-- | :-- | :-- | :-- |
| DIS | [DIS5K-TR](https://xuebinqin.github.io/dis/index.html) | `DIS-TR` | [`DIS-VD`](https://xuebinqin.github.io/dis/index.html), [`DIS-TE1` ~ `DIS-TE4`](https://xuebinqin.github.io/dis/index.html) |
| COD | [COD10K-TR](https://github.com/DengPingFan/SINet), [CAMO-TR](https://sites.google.com/view/ltnghia/research/camo) | `TR-COD10K+TR-CAMO` | [`TE-COD10K`](https://github.com/DengPingFan/SINet), [`TE-CAMO`](https://sites.google.com/view/ltnghia/research/camo), [`NC4K`](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment), [`CHAMELEON`](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/) | `TR-DUTS` | [`DAVIS-S`](https://github.com/yi94code/HRSOD), [`TE-HRSOD`](https://github.com/yi94code/HRSOD), [`TE-UHRSD`](https://github.com/iCVTEAM/PGNet), [`TE-DUTS`](https://saliencydetection.net/duts/), [`DUT-OMRON`](https://saliencydetection.net/dut-omron/) |
| HRSOD | [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | `TR-HRSOD+TR-UHRSD` | same as above |
| HRSOD | [DUTS-TR](https://saliencydetection.net/duts/), [HRSOD-TR](https://github.com/yi94code/HRSOD), [UHRSD-TR](https://github.com/iCVTEAM/PGNet) | `TR-DUTS+TR-HRSOD+TR-UHRSD` | same as above |

**No extra data.** No benchmark model sees any image outside the training split listed in its row. The backbone is [DINOv3](https://github.com/facebookresearch/dinov3), a self-supervised model pretrained by its authors without annotations.

**Official pages, sizes, papers and licenses.** Download each dataset from its authors' page. The numbers are image / ground-truth pairs. `License of the data` is what the authors of a dataset state for its data, with a link to their statement, or to the official page where they state none.

| Dataset | Official page | Role (images) | Paper | License of the data |
| :-- | :-- | :-- | :-- | :-- |
| [DIS5K](https://xuebinqin.github.io/dis/index.html) | project page | DIS: training (3,000), validation (470), test (500 in each of `DIS-TE1` ~ `DIS-TE4`) | [ECCV 2022](https://arxiv.org/abs/2203.03041) | [DIS5K Terms of Use: non-commercial research or education, no redistribution](https://github.com/xuebinqin/DIS/blob/main/DIS5K-Dataset-Terms-of-Use.pdf) |
| [COD10K](https://github.com/DengPingFan/SINet) | GitHub | COD: training (3,040), test (2,026) | [CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Fan_Camouflaged_Object_Detection_CVPR_2020_paper.html) | [Non-commercial purposes only](https://github.com/DengPingFan/SINet#9-license) |
| [CAMO](https://sites.google.com/view/ltnghia/research/camo) | project page | COD: training (1,000), test (250) | [CVIU 2019](https://arxiv.org/abs/2105.09451) | [CC BY-NC-SA 4.0](https://sites.google.com/view/ltnghia/research/camo) |
| [NC4K](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) | GitHub | COD: test (4,121) | [CVPR 2021](https://arxiv.org/abs/2103.04011) | [Not stated](https://github.com/JingZhang617/COD-Rank-Localize-and-Segment) |
| [CHAMELEON](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | project page | COD: test (76), not reported in the paper | [Unpublished manuscript](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) | [Not stated](https://www.polsl.pl/rau6/chameleon-database-animal-camouflage-analysis/) |
| [DUTS](https://saliencydetection.net/duts/) | project page | HRSOD: training (10,553), test (5,019) | [CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_Learning_to_Detect_CVPR_2017_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/duts/) |
| [HRSOD](https://github.com/yi94code/HRSOD) | GitHub | HRSOD: training (1,610), test (400) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated](https://github.com/yi94code/HRSOD) |
| [UHRSD](https://github.com/iCVTEAM/PGNet) | GitHub | HRSOD: training (4,932), test (988) | [CVPR 2022](https://arxiv.org/abs/2204.05041) | [Not stated for the data; the code repository is MIT](https://github.com/iCVTEAM/PGNet) |
| [DUT-OMRON](https://saliencydetection.net/dut-omron/) | project page | HRSOD: test (5,168) | [CVPR 2013](https://openaccess.thecvf.com/content_cvpr_2013/html/Yang_Saliency_Detection_via_2013_CVPR_paper.html) | [Not stated; annotations: all rights reserved](https://saliencydetection.net/dut-omron/) |
| [DAVIS-S](https://github.com/yi94code/HRSOD) | GitHub (released with [HRSOD](https://github.com/yi94code/HRSOD)) | HRSOD: test (92) | [ICCV 2019](https://arxiv.org/abs/1908.07274) | [Not stated; its source, DAVIS, is CC BY-NC 4.0](https://github.com/yi94code/HRSOD) |


## 3. General-use models

### 3.1 The pool

The pool has two parts.

**(a) All the datasets of the latest general-use BiRefNet weight** (the `2048x2048` one in the [model zoo of BiRefNet](https://github.com/ZhengPeng7/BiRefNet#model-zoo)): DIS5K, HRSOD, UHRSD and HRS10K for segmentation; P3M-10k, AM-2k, AIM-500, Human-2k, Distinctions-646, HIM2K, PPM-100 and TR-humans for matting and portraits, with BG-20k as the backgrounds composited behind Human-2k and Distinctions-646. They are taken unfiltered for now; the filtering of Section 3.2 may later be applied to them as well.

<!-- TODO(release): the exact list of part (a) used for BiRefNet-V2, once the training lists are frozen. -->

**(b) 16 newly collected datasets**, 217,223 image-mask pairs in total after our conversion to image-mask pairs (DAVIS 2017, MoCA-Mask and YouTubeMatte are sampled at evenly spaced frames of each sequence; BIG and Finegrain Product Masks Lite merge the masks of one image into one pair; HHM50K drops repeated photos and empty alphas):

| Dataset | Mask type | Source | Pairs | Official page |
| :-- | :-- | :-- | --: | :-- |
| [RenderMatte](https://huggingface.co/datasets/Renz-7/RenderMatte-dataset) | matting | synthetic (rendered) | 85,533 | Hugging Face |
| [HHM50K](https://github.com/nowsyn/SparseMat) | matting | real | 52,074 | GitHub; we downloaded this [Hugging Face copy](https://huggingface.co/datasets/waterfly/HHM50K) |
| [WireSeg-36K](https://huggingface.co/datasets/DeformX/WireSeg-36K) | segmentation | training part synthetic, test part real | 36,300 | Hugging Face |
| [CAMotion](https://github.com/Garyson1204/CAMotion) | segmentation | real | 30,028 | GitHub |
| [ThinObject-5K](https://github.com/liewjunhao/thin-object-selection) | segmentation | synthetic (composited) | 5,748 | GitHub |
| [HHM2K](https://github.com/nowsyn/SparseMat) | matting | real | 2,000 | GitHub |
| [ToonOut](https://huggingface.co/datasets/joelseytre/toonout) | transparency mask (soft) | synthetic (generated) | 1,228 | Hugging Face |
| [UHRIM](https://huggingface.co/datasets/dafbgd/UHRIM) (test part) | matting | synthetic (composited) | 1,000 | Hugging Face |
| [DAVIS 2017](https://davischallenge.org/davis2017/code.html) (full resolution) | segmentation | real | 896 | project page |
| [MoCA-Mask](https://xueliancheng.github.io/SLT-Net-project/) | segmentation | real | 865 | project page |
| [YouTubeMatte](https://github.com/pq-yang/MatAnyone) | matting | synthetic (composited) | 640 | GitHub |
| [MSU Video Matting Benchmark](https://videomatting.com/) (three public sequences) | matting | synthetic (composited) | 585 | project page |
| [BIG](https://github.com/hkchengrex/CascadePSP/blob/master/docs/dataset.md) | segmentation | real | 104 | GitHub |
| [Finegrain Product Masks Lite](https://huggingface.co/datasets/finegrain/finegrain-product-masks-lite) | not stated (measured: binary) | real | 103 | Hugging Face |
| [DAVIS-S](https://github.com/yi94code/HRSOD) | segmentation | real | 92 | GitHub |
| [alphamatting.com](https://www.alphamatting.com/) | matting | real | 27 | project page |

The source label is taken from each dataset's own description. Synthetic and composited pairs make up 60.2% of part (b) (130,734 of 217,223).

### 3.2 How the new datasets are filtered

Merging many sources brings in broken files, repeated images, images that also sit in test sets, and annotations of very uneven quality. Every pair of part (b) therefore goes through the same pipeline. Each step yields a criterion; Section 3.3 states which quality level applies which.

1. **Integrity.** A pair is *invalid* only when it is a plain error: an undecodable file, an image and a mask of different sizes, or a constant / empty / full mask. 80 pairs were invalid, leaving 217,143 valid ones. These are the only pairs ever removed from the converted data itself; every later step only writes an exclusion list.
2. **Resolution.** Pairs below `768x768` in area are flagged; in the datasets whose mask type is matting in the table above, only pairs below `600x600`.
3. **Duplicates and leaks.** Repeated and near-repeated images among the part (b) directories of the same role (training, validation or test) are reduced to one, unless their masks differ (the same image annotated for different targets is kept). An image that also appears, exactly or nearly, in a part (b) directory of higher priority (test > validation > training) is dropped from the lower-priority side, never from the test side. Both checks cover part (b) only: whether part (b) overlaps part (a), or the two held-out test sets of the general-use models (DIS-VD and TE-P3M-500-NP), has not been checked yet.
4. **Annotation quality.** The pairs that the leak, resolution and exact-duplicate rules keep are scored on a five-point scale for the quality of their mask (boundary, completeness, fine detail) and for how demanding they are. The scoring is done by a vision-language model that follows a written rubric, not by human annotators. When 160 pairs were scored a second time, its keep/drop decision was the same for all of them at the "score at least 3" line and for 93% (149) at the "score at least 4" line; pairs that pass the stricter line and score at least 3 of 5 for difficulty are therefore submitted, unless a duplicate or leak rule already excludes them, to a second, adversarial check that tries to refute both scores.
5. **Video redundancy.** Among video frames, a frame is kept only when its mask differs enough from the last kept frame of its sequence.

Two principles hold throughout:

+ **Only the annotation is judged**, apart from the resolution gate. Image content, photographic quality, foreground share and material are diversity, not defects. Only the strictest level additionally drops easy pairs, near duplicates and near-static video frames.
+ **Test sets are never filtered.** The lists apply to a directory only when it is used for training. For evaluation, a test set is used in the version released by its authors, not in our converted copy.

### 3.3 Three quality levels

The outcome is three ready-made exclusion lists. A stricter level contains every exclusion of the looser ones.

| Level | What it removes | Excluded | Remaining of 217,143 |
| :-- | :-- | --: | --: |
| `low` | leaks: copies of images that sit in a test or validation directory | 333 | 216,810 |
| `medium` | + pairs under the resolution gate, exact duplicates, masks scored below 3 | 19,953 | 197,190 |
| `high` *(default)* | + near duplicates, matting pairs between `600x600` and `768x768`, masks scored below 4, easy pairs (difficulty below 3 of 5), pairs refuted by the adversarial check, near-static video frames | 109,378 | 107,765 |

<details><summary>Remaining pairs per dataset</summary>

| Dataset | Valid | `medium` | `high` |
| :-- | --: | --: | --: |
| RenderMatte | 85,529 | 81,875 | 47,949 |
| HHM50K | 52,040 | 49,581 | 20,589 |
| WireSeg-36K | 36,300 | 35,989 | 29,101 |
| CAMotion | 29,990 | 19,227 | 3,997 |
| ThinObject-5K | 5,748 | 3,601 | 2,026 |
| HHM2K | 2,000 | 1,996 | 1,540 |
| ToonOut | 1,228 | 1,219 | 790 |
| UHRIM (test part) | 1,000 | 1,000 | 977 |
| DAVIS 2017 (full resolution) | 896 | 826 | 393 |
| MoCA-Mask | 861 | 663 | 155 |
| YouTubeMatte | 640 | 505 | 65 |
| MSU Video Matting Benchmark | 585 | 386 | 33 |
| BIG | 104 | 104 | 44 |
| Finegrain Product Masks Lite | 103 | 99 | 42 |
| DAVIS-S | 92 | 92 | 40 |
| alphamatting.com | 27 | 27 | 24 |
| **All** | **217,143** | **197,190** | **107,765** |

</details>

`high` is the default for the general-use weights. It is deliberately strict: roughly half of the valid pairs are dropped, on the view that for a model whose job is fine structure, a wrong boundary in the ground truth costs more than a missing image.

<!-- TODO(release): publish the three exclusion lists, the per-pair scores and the full protocol document, and link them here. -->


## 4. Which test sets are valid for which model

+ **Benchmark models**: no test set of their task is in their training data, so every one of them is valid.
+ **General-use models**: a general-use pool can contain the test splits of benchmarks; the general-use BiRefNet weights, for instance, were trained with DIS-TE1 ~ DIS-TE4 among others. A benchmark whose test split is in the pool of a model can **not** be used to evaluate that model, and numbers measured that way must not be compared with the benchmark tables of the paper.
+ **Held-out sets of the general-use models**: DIS-VD and TE-P3M-500-NP; they will be confirmed with each weight.

<!-- TODO(release): for each general-use weight, the exact held-out test sets and the scores on them. -->


## 5. Licensing

+ **Code**: MIT License.
+ **Backbone**: the checkpoints contain DINOv3 weights, which are distributed under the DINOv3 License.
+ **Datasets**: every dataset keeps the terms set by its own authors, and these terms differ: some datasets allow commercial use, several are released for non-commercial research only, and some state no terms at all. Please obtain each dataset from its official page and read its terms there. What the authors of each benchmark dataset state is listed in the last table of [Section 2](#2-benchmark-models).

If you plan to use a general-use model commercially, check the terms of the datasets it was trained on; the list of datasets will be given with each weight for exactly this reason.

<!-- TODO(release): the same license column for the datasets of the general-use pool (Section 3.1), as stated on their official pages, re-checked on the release date. -->


## 6. Training on your own data

The code accepts training data in two ways.

**By folder (default).** Put each dataset at `${data_root_dir}/TASK_NAME/DATASET_NAME/{im,gt}` and name the datasets in `training_set` of `configs/task.py`, joined by `+`. All pairs of those folders are used.

**By list file.** Set `train_list` in `configs/task.py` to a text file with one pair per line:

```
# lines starting with '#' are comments
DIS5K/DIS-TR/im/0001.jpg<TAB>DIS5K/DIS-TR/gt/0001.png
```

Both paths are relative to `data_root_dir` and separated by a tab character (written `<TAB>` above; the file names are only an example). A list file is the way to train on a filtered subset, such as one of the quality levels above, without copying or deleting any file.

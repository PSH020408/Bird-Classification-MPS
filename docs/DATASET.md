# Course bird dataset

**Implementation and experiments: PARK, SEHO**

The release contains the exact local course split: 8,988 labeled training images
in 200 numeric class folders and 1,400 public-validation images with IDs
0000–1399. It does not contain the 1,400 private-test images or undisclosed
validation labels. The archive preserves every image byte and class-folder name.

The source is [Caltech-UCSD Birds-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/),
by Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona and Serge Belongie.
See the [CaltechDATA record](https://data.caltech.edu/records/65de6-vp158),
DOI 10.22002/D1.20098, and technical report CNS-TR-2011-001 (2011).
The course's renamed/split files are not the official benchmark train/test split.

## Use and attribution

The provider restricts image use to non-commercial research and educational
purposes and states that it does not own the photographs' copyrights. This
educational coursework release retains that source notice. PARK, SEHO is the
author of the implementation and experiments, not the photographer or creator of
the underlying dataset. The image collection is not covered by a blanket software
license. Retain source attribution and the original image-use conditions.

The provider also documents overlap with ImageNet. ImageNet-pretrained results
here should be interpreted as course-competition results, not a claim of a
cleanly separated global benchmark.

## Layout and integrity

```text
data/dataset/
  DATASET_NOTICE.md
  DATASET_MANIFEST.json
  train/000_Black_footed_Albatross/*.jpg
  ...
  train/199_Winter_Wren/*.jpg
  val/0000.jpg ... 1399.jpg
```

The release ZIP is stored separately from Git history. The download command checks
the archive size and SHA-256, then checks every extracted image against the
manifest. The source repository includes the class map, all image hashes and the
seed-42 internal training/holdout paths.

Two validation IDs, 0646 and 1319, have identical bytes. Both are retained because
the competition requires an entry for every ID; this pair does not cross the
training/public-validation boundary.

```bash
bird-download --asset dataset --destination data
bird-data-audit --dataset data/dataset --verify evidence/dataset-manifest.json
```

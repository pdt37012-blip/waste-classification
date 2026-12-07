# Merged waste dataset — paper/trash supplement

This dataset retains the old curated classes, removes the agreed noisy paper/trash subgroups, and adds only paper/trash from RealWaste, the Calheta facility subset, NexTech14, and CLICK.

| Class | Images | Gap to 3,500 |
|---|---:|---:|
| cardboard | 3678 | 0 |
| glass | 3667 | 0 |
| metal | 3712 | 0 |
| paper | 3551 | 0 |
| plastic | 4033 | 0 |
| trash | 4109 | 0 |

CLICK paper crops come from manually reviewed instance polygons; CLICK trash additions are annotated outdoor litter scenes without paper annotations. NexTech14 augmentation variants were excluded. Exact and near duplicates within each target class were filtered by source pHash (Hamming distance ≤5).

Licenses are mixed. NexTech14-derived images are CC BY-NC 4.0 and therefore carry a non-commercial restriction. The Mendeley CLICK record identifies CC BY 4.0; its mirrored archive README says “license to be added,” so the source and record license are preserved in the manifest for traceability. Do not treat this mixed-license dataset as having one blanket license.

Attribution: [UCI RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste); [Mendeley Recyclable Waste](https://data.mendeley.com/datasets/h5pxbsdz4m/1); [Mendeley NexTech14](https://data.mendeley.com/datasets/p6hgv27jh4/1); [Mendeley CLICK Trash](https://data.mendeley.com/datasets/htcvvz6fm2/1). Per-image source, license, source/crop hashes and filtering notes are in manifest.csv. See dataset_report.json for class and source totals.

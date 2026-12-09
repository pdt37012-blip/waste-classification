# Normalized model results

## Stage 1 — TrashNet, 70/30

Validation metrics below were recomputed from the retained checkpoints on the
stage 1 validation split (`N=759`).

| Normalized run | Model variant | Validation accuracy |
|---|---|---:|
| `resnet18_finetune_cbam_layer3_stage1` | CBAM, layer 3 | 93.54% |
| `resnet18_finetune_cbam_layer4_stage1` | CBAM, layer 4 | 93.94% |
| `resnet18_finetune_eca_layer3_stage1` | ECA, layer 3 | 79.18% |
| `resnet18_finetune_eca_layer4_stage1` | ECA, layer 4 | 92.36% |
| `resnet18_finetune_stage1_ftlr_0p0001` | Fine-tune, LR 0.0001 | 88.54% |
| `resnet18_finetune_stage1_ftlr_0p01` | Fine-tune, LR 0.01 | 93.68% |
| `resnet18_frozen_stage1` | Frozen backbone | 82.35% |
| `resnet18_scratch_stage1` | Scratch | 87.48% |
| `resnet18_finetune_smm_layer3_stage1` | SMM, layer 3 | 94.07% |
| `resnet18_finetune_smm_layer4_stage1` | SMM, layer 4 | 93.28% |

The saved training summary for `resnet18_finetune_eca_layer3_stage1` reports
88.54%, while reevaluating its checkpoint on the deterministic validation split
produced 79.18%. Its confusion matrix and metrics reflect the reevaluation; the
run is retained with this discrepancy visible for follow-up.

## Stage 2 — Waste merged dataset, 70/15/15

Validation and test metrics were evaluated on the deterministic stage 2 splits
(`N=3,412` validation and `N=3,413` test).

| Normalized run | Attention layer | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| `resnet18_finetune_smm_layer4_stage2_07122026_085631` | 4 | 90.36% | 89.86% |
| `resnet18_finetune_smm_layer4_stage2_07122026_044049` | 4 | 90.36% | 89.86% |
| `resnet18_finetune_cbam_layer3_stage2_07122026_003556` | 3 | 89.89% | 90.21% |
| `resnet18_finetune_cbam_layer4_stage2_06122026_140203` | 4 | 90.71% | 89.66% |
| `resnet18_finetune_smm_layer3_stage2_07122026_220414` | 3 | 90.27% | 90.16% |

Each run's analysis directory contains a full confusion matrix and metrics.
Stage 2 test confusion matrices and prediction CSVs are in the corresponding
`*_test_analysis` directories.

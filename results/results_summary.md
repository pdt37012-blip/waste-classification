# Tổng hợp kết quả (`val = 0.3`, `image_size = 256`) — Sắp xếp theo Macro F1

| Tên Model | Macro F1 | Val Acc | Val Loss | Epoch Best | Số Epoch Chạy |
|---|---:|---:|---:|---:|---:|
| `resnet18_cbam` (`layer4`) | **93.64%** | 93.94% | **0.2390** | 70 | 110 |
| `resnet18_smm` (`layer3`) | **92.87%** | **94.07%** | 0.2727 | 40 | 80 |
| `resnet18_smm_layer4` (`layer4`) | 87.87% | 88.54% | 0.4257 | 290 | 300 |
| `resnet18_eca` (`layer3`) | 87.86% | 88.80% | 0.3985 | 246 | 300 |
| `resnet18_cbam` (`layer3`) | 87.83% | 89.06% | 0.4287 | 132 | 300 |
| `resnet18_scratch` | 86.03% | 87.48% | 0.4578 | 270 | 300 |
| `resnet18_fine_tune` | — | 93.68% | 0.2640 | 32 | 72 |
| `resnet18_cbam` (`layer3`) | — | 93.54% | 0.2871 | 53 | 93 |
| `resnet18_smm` (`layer4`) | — | 93.28% | 0.2926 | 19 | 59 |
| `resnet18_smm` (`layer3`) | — | 92.49% | 0.2994 | 27 | 67 |
| `resnet18_eca` (`layer3`) | — | 92.36% | 0.3337 | 32 | 72 |
| `resnet18_smm` (`layer3`) | — | 88.93% | 0.5521 | 95 | 300 |
| `resnet18_eca` (`layer3`) | — | 88.54% | 0.4138 | 194 | 300 |
| `resnet18_fine_tune` | — | 88.54% | 0.4027 | 139 | 300 |
| `resnet18_smm` (`layer3`) | — | 88.27% | 0.4535 | 176 | 300 |
| `resnet18_se` (`layer3`) | — | 88.14% | 0.4244 | 187 | 300 |
| `resnet18_cbam` (`layer4`) | — | 87.75% | 0.4553 | 173 | 300 |
| `resnet18_frozen` | — | 82.35% | 0.5377 | 76 | 300 |
| `resnet18_smm` (`layer3`) | — | 80.37% | 0.9781 | 141 | 300 |

# JEPA models for medical image segmentation and classification (diploma project)

| Folder | Semester | Content |
|---|---|---|
| [`semester1/`](semester1/README.md) | summer 2026 | BraTS (FLAIR), binary tumour segmentation: I-JEPA ViT-H/16 (slice by slice) and V-JEPA 2 ViT-L (64 slices as video). Original code, paths in its README are relative to `semester1/`. |
| [`vjepa21/`](vjepa21/README.md) | winter 2026/27 | V-JEPA 2.1 ViT-B/16: lung ultrasound segmentation (9 classes) and presence classification (lung sliding present / absent / lung point), BraTS segmentation of WT / TC / ET / RC. |

Results for lung ultrasound (Slovak): [vjepa21/docs/LUS_vysledky_SK.md](vjepa21/docs/LUS_vysledky_SK.md).
Trained weights and visualisations: Synology `synology.cit.fei.tuke.sk`, folder `/datasets/APVV_Lung/DmytroSholtys_JEPA2_1/`.

# Literature review: V-JEPA-style video encoders for (lung) ultrasound segmentation

Compiled 2026-10-24 for the LUS task (see `EXPERIMENTS.md`). Search was done with web search/fetch only.

**Verification legend**
- **[V]**: verified by me from the paper's full text (arXiv HTML/PMC) or the official repo code.
- **[A]**: verified from the abstract or landing page only. Details beyond the abstract are not checked.
- **[S]**: secondary source (search snippet, review or citing paper). Treat as unverified.
- **[K]**: well-known background paper cited from prior knowledge. Numbers are not re-checked here.

**Our baseline, for reference.** V-JEPA 2.1 ViT-B/16 at 384 px, frozen. Tokens of the annotated frame's temporal slot from layers 2/5/8/11 go into a DPT-lite decoder (3.4M params) with 9 sigmoid outputs. Loss is BCE + soft Dice, trained 15 epochs. Test macro Dice: 0.30 (linear probe, 1 frame), 0.35 (DPT, 1 frame), 0.387 (clip 16), 0.417 (clip 32). LP-FT of the last 2–4 blocks gave no gain.

---

## 0. Bottom line

1. **Few V-JEPA segmentation papers exist.** I found only one peer-reviewable paper that uses V-JEPA for medical segmentation: Ellis et al. 2025, on cardiac ultrasound (CAMUS). The large echo JEPA model (EchoJEPA, 2026) evaluates no segmentation at all. I found no V-JEPA/JEPA paper on lung ultrasound, endoscopy, surgical video or MRI segmentation.
   - One JEPA chest X-ray segmentation chapter exists (Seg-JEPA, [S]).
   - The official V-JEPA 2.1 paper evaluates dense tasks only with **linear probes** (segmentation, depth) and **training-free label propagation** (VOS). It does not use DPT, UperNet or Mask2Former heads.
2. **Our design choices are consistent with V-JEPA 2.1's own design.** Layers [2, 5, 8, 11] are exactly the hierarchical ("deep self-supervision") output layers the ViT-B/16 encoder exposes in the official code. The paper reports that, with deep self-supervision, the last layer alone is already strong, and using 4 layers adds only a little (ViT-L, ADE20K: 42.0 → 43.9 mIoU).
3. **Model size is the largest frozen-probe lever reported for V-JEPA 2.1.** The distilled ViT-L beats the distilled ViT-B by about 4.7 mIoU on ADE20K, 6.5 on Cityscapes and 0.07 RMSE on NYUv2.
4. **Several lung-ultrasound results are close to our setting:**
   - Howell et al. 2024: transfer to small clinical datasets gave Dice of only 0.48 (pleural effusion) and 0.32 (consolidation).
   - Roy et al. 2020: Dice 0.64 → 0.75 for the union of COVID markers, from an ensemble of U-Net, U-Net++ and DeepLabv3+.

   Our 0.417 macro Dice over 9 classes, including thin artefacts and *dynamic* classes (lung sliding), is not out of line with these numbers.
5. **Adaptation.** Across medical and dental segmentation, LoRA matches full fine-tuning and beats frozen features on the *hard* classes. In-domain continued SSL with most blocks frozen gave the largest gain in the only V-JEPA ultrasound paper (CAMUS Dice 0.747 → 0.828).

---

## 1. V-JEPA / V-JEPA 2 / V-JEPA 2.1 and related video/image SSL encoders for dense prediction

### 1.1 V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning [V]

- **Reference:** Mur-Labadia, Muckley, Bar, Assran, Sinha, Rabbat, LeCun, Ballas, Bardes (Meta), March 2026. arXiv:2603.14482. Paper: https://arxiv.org/abs/2603.14482. Repo: https://github.com/facebookresearch/vjepa2
- **Method:** Four changes to V-JEPA 2:
  - a dense predictive loss on *all* tokens (visible and masked);
  - deep self-supervision, where the loss is applied to 4 encoder levels (for ViT-G, blocks [12, 24, 36, 48]);
  - multi-modal tokenizers (a 2D/image tokenizer and a 3D/video tokenizer);
  - model and data scaling.
- **Pretraining:** 16 frames at 256 px, with a cool-down at **64 frames, 384 px**.
- **ViT-B and ViT-L:** Distilled from a frozen ViT-G teacher. The distillation loss uses only the teacher's last layer.
- **Dense evaluation protocol (Appendix C):** all evaluations use a **frozen** encoder.
  - *Semantic segmentation* (ADE20K, Cityscapes, VOC12):
    - head: **linear probe on last-block patch features** (already LayerNorm-ed), following DINOv3;
    - input: 1024 patch tokens (512×512 for ADE20K/VOC; 1024 px height for Cityscapes);
    - optimizer: AdamW;
    - lr sweep {1.5e-3, 8e-4, 5e-4, 8e-5}; weight decay sweep {0.1, 0.01, 1e-4};
    - tokenizer: 2D image tokenizer;
    - epochs and batch size are not stated.
  - *Depth* (NYUv2, KITTI):
    - head: linear head plus BatchNorm on frozen patch features, last layer only;
    - the paper states: "we do not utilize intermediate layers";
    - lr sweep {1.5e-3 … 3e-5}; weight decay {1e-3, 1e-4}.
  - *Video object segmentation* (DAVIS-17, YouTube-VOS):
    - method: training-free kNN **label propagation** on frozen features (cosine similarity), with the 3D video tokenizer;
    - input: shorter side 480 px;
    - best setting: 15 context frames, spatial radius 12, top-5 neighbours, temperature 0.2.
- **Results, Table 8:**

| Model | ADE20K mIoU | Cityscapes mIoU | VOC12 mIoU | NYUv2 RMSE | DAVIS J&F |
|---|---|---|---|---|---|
| V-JEPA 2.1 ViT-G (2B) | 47.9 | 73.5 | 85.0 | 0.307 | 69.0 |
| V-JEPA 2.1 ViT-g (1B) | 47.8 | 71.8 | 84.7 | 0.350 | 68.1 |
| V-JEPA 2 ViT-g | 24.4 | 45.9 | 63.9 | 0.642 | 52.5 |
| DINOv3 7B | 55.9 | 81.1 | 86.6 | 0.309 | 71.1 |
| DINOv2 g | 49.5 | 75.6 | 83.1 | 0.372 | 63.9 |

- **Distilled models, Table 11:**

| Model | ADE20K mIoU | Cityscapes mIoU | VOC12 mIoU | NYU RMSE | KITTI RMSE | DAVIS J&F |
|---|---|---|---|---|---|---|
| ViT-B (distilled) | 42.0 | 64.5 | 78.0 | 0.408 | 2.850 | 67.0 |
| ViT-L (distilled) | 46.7 | 71.0 | 83.9 | 0.336 | 2.490 | 68.7 |
| ViT-L (from scratch) | 42.0 | 66.7 | 79.6 | 0.381 | 2.914 | 64.5 |

- **Last layer vs 4 layers (Appendix D.1, ViT-L, Table 13):**

| Setting | ADE20K mIoU (last / 4 layers) | NYU RMSE (last / 4 layers) |
|---|---|---|
| Without deep self-supervision | 34.9 / 39.1 | 0.513 / 0.463 |
| **With** deep self-supervision | 42.0 / 43.9 | 0.381 / 0.370 |

- **Code facts [V] (`app/vjepa_2_1/models/vision_transformer.py`, `src/hub/backbones.py`):**
  - For depth 12 with 4 outputs, `out_layers_distillation = [2, 5, 8, 11]`. Each level has its own LayerNorm (`norms_block`).
  - An input with `T == img_temporal_dim_size` (=1 in the hub entrypoints) goes through a separate image tokenizer (`patch_embed_img`, tubelet 1) plus a modality embedding. So our "single frame" runs use the image path; clips use the video path (tubelet 2).
  - RoPE is used with `interpolate_rope=True`, so resolutions other than 384 are supported.
  - The hub entrypoints load **both encoder and predictor** with `strict=True`. The predictor is therefore available for continued in-domain SSL.
- **Relevance for us:**
  - The paper validates frozen, last-layer-dominated dense features.
  - ViT-L is the obvious next encoder.
  - 64-frame / 384 px is the regime the model was cooled down on.
  - Label propagation is a ready-made tool for pseudo-labelling our unannotated frames.
  - Open question: the distilled ViT-B was trained only on the teacher's last layer. Whether its intermediate `norms_block` outputs are as meaningful as the ViT-G's is not stated. A "last layer only" ablation is cheap and worth running.

### 1.2 V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning [V, partial]

- **Reference:** Assran et al. (Meta), June 2025. arXiv:2506.09985. https://arxiv.org/abs/2506.09985
- **Evaluation:** Frozen encoder plus a **4-block attentive probe** (3 self-attention blocks and 1 cross-attention block with a learnable query, 16 heads). It covers classification and anticipation only, with **no dense evaluation**.
  - Resolution is 256 px (384 for ViT-g384).
  - Clips are 16–64 frames (e.g. SSv2 16×2×3; ViT-g384 64×2×3).
  - Probe lr, epochs and batch size are in an appendix table I could not read.
- **Frame-count findings:**
  - "Increasing the video duration and resolution during evaluation leads to a significant improvement."
  - Going from 16 to 64 eval frames gives up to +9.7 points on average (App. A.4.3).
  - The authors report no gain beyond 64 frames on their tasks.
- **Relevance for us:** This supports trying clip 64 (now running). It suggests not going beyond 64.

### 1.3 V-JEPA (v1): Revisiting Feature Prediction for Learning Visual Representations from Video [K]

- **Reference:** Bardes et al. 2024, arXiv:2404.08471. https://arxiv.org/abs/2404.08471
- **Setup:** Frozen evaluation with attentive probes, 16-frame clips, ViT-L/H.
- **Relevance for us:** This is the encoder (via the public ViT-L weights) used by Ellis et al. (§2.1).

### 1.4 DINOv2 [V]

- **Reference:** Oquab et al. 2023/2024 (TMLR). arXiv:2304.07193. https://arxiv.org/abs/2304.07193
- **Segmentation protocol** (frozen encoder):
  - *linear*: last layer, 512 px;
  - *+ms*: concatenation of the **last 4 layers**, 640 px, and multi-scale test-time augmentation.
- **ADE20K, ViT-B/14:** 47.3 (linear) vs 51.3 (+ms) mIoU.
- **Depth protocol:**
  - *lin.1*: last layer;
  - *lin.4*: layers {3, 6, 9, 12} for ViT-B, {5, 12, 18, 24} for ViT-L, {10, 20, 30, 40} for ViT-g;
  - *DPT*: DPT decoder on the frozen model.
- **NYUv2 RMSE, ViT-B/14:** lin.1 0.399 → lin.4 0.362 → DPT 0.317.
- **Relevance for us:** This is a standard reference for "4 evenly spaced layers + DPT head on a frozen ViT". On DINOv2 (without deep self-supervision) DPT gives a clear gain over linear heads. That matches our linear 0.30 → DPT 0.35.

### 1.5 DINOv3 [A/S]

- **Reference:** Siméoni et al. (Meta), Aug 2025. arXiv:2508.10104. https://arxiv.org/abs/2508.10104
- **Protocol [A]:** The frozen-backbone linear probe on LayerNorm-ed patch features is the protocol V-JEPA 2.1 copies.
- **Mask2Former result [S]:** About 63.0 mIoU on ADE20K with a frozen 7B backbone. This comes from a secondary source only.
- **Relevance for us:** This is the strongest image baseline for dense features. A frame-wise DINOv3 ViT-B/L with the same DPT is a fair "image vs video encoder" ablation for the thesis.

### 1.6 Scaling 4D Representations [A]

- **Reference:** Carreira et al. (Google DeepMind), Dec 2024. arXiv:2412.15212. https://arxiv.org/abs/2412.15212
- **Findings [A]:** Video MAE encoders scaled from 20M to 22B parameters, evaluated with frozen readouts on depth, point/object tracking and camera pose. Performance keeps improving with scale.
- **Not verified:** I did not check the encoder list or readout details.
- **Relevance for us:** This is more evidence that frozen video features plus scale help spatio-temporal dense tasks.

### 1.7 VideoMAE / VideoMAE v2 [K]

- **Reference:** Tong et al. 2022 (NeurIPS), arXiv:2203.12602; Wang et al. 2023 (CVPR), arXiv:2303.16727.
- **Dense prediction:** Not evaluated in the original papers.
- **Medical segmentation:** In the medical papers below (Ellis 2025, DISCOVR 2025), VideoMAE is consistently *below* V-JEPA and below domain-specific video SSL for frozen segmentation.
- **Relevance for us:** VideoMAE is not worth trying as a replacement encoder.

---

## 2. JEPA / V-JEPA in medical imaging

### 2.1 Self-Supervised Ultrasound-Video Segmentation with Feature Prediction and 3D Localised Loss [V]

- **Reference:** Ellis, Mendel, Bulpitt, Parsa, Byrne, Ali, July 2025. arXiv:2507.18424. https://arxiv.org/abs/2507.18424
- **Claim:** The authors call this the first application of V-JEPA to ultrasound video.
- **Task:** Cardiac ultrasound segmentation on CAMUS (500 patients; LV endocardium, LV epicardium, LA).
- **Encoder:** Public V-JEPA (v1) ViT-L/16 with tubelet 2×16×16, 16 frames, frame step 4, 224 px.
- **Adaptation:**
  - The encoder gets **continued V-JEPA pretraining on CAMUS** for 300 epochs (AdamW, cosine lr 2e-4 → 1e-6, 20 warmup epochs, L1 feature loss).
  - In the best variants, **12 or 16 of the 24 blocks are frozen during this pretraining**. The authors say this reduces overfitting to the small dataset.
  - An optional auxiliary "3D localisation" loss predicts relative 3D offsets of tokens with MSE, weighted λ·L_jepa + (1−λ)·L_ll, best λ = 0.25.
- **Downstream:** The encoder is **frozen**, followed by an attentive probe and a shallow decoder (2 transposed-conv layers).
  - Loss: cross-entropy. Optimizer: AdamW, cosine lr 1e-3 → 0.
  - 300 epochs, batch size 4. No augmentations are described.
- **Results (Dice):**

| Method | 100% data | 10% data |
|---|---|---|
| Supervised ViT-L | 0.681 | 0.605 |
| VideoMAE | 0.708 | 0.590 |
| V-JEPA | 0.747 | 0.644 |
| V-JEPA (12 blocks frozen in pretraining) | 0.795 | 0.683 |
| V-JEPA (16 blocks frozen) | 0.828 | 0.734 |
| V-JEPA (16 blocks frozen) + localisation loss | **0.834** | **0.751** |

- **Relevance for us:** This is the most direct evidence. **In-domain continued V-JEPA pretraining on the target videos, with most blocks frozen**, gave about +8 Dice points under a frozen downstream protocol. The localisation loss gave a further +0.6 to +5 points, most in the low-data setting. We have about 344 videos (247 labelled + 97 unlabelled), roughly the CAMUS scale.

### 2.2 EchoJEPA: A Latent Predictive Foundation Model for Echocardiography [V]

- **Reference:** Munim, Fallahpour, …, Bo Wang, Feb 2026. arXiv:2602.02603. https://arxiv.org/abs/2602.02603
- **Model:** Built on V-JEPA 2: ViT-G (1.1B) pretrained on 18.1M echo videos, and ViT-L pretrained on 525K MIMIC-IV-Echo clips.
- **Ultrasound-specific pretraining changes:**
  - sampling raised from 4 to 24 fps;
  - aspect-ratio augmentation narrowed to 0.9–1.1;
  - crop scale narrowed to 0.5–1.0.
- **Downstream:** **Frozen** encoder plus attentive probe (depth 4, 16 heads), lr {1e-4, 5e-5}, wd {0.01, 0.1, 0.4}. Inputs are 16 frames at 224 px.
- **Segmentation:** None. The authors list it as future work.
- **Results:**
  - EchoJEPA-L vs a compute-matched VideoMAE-L on LVEF: MAE 5.97 vs 8.15.
  - View accuracy: 85.5% vs 40.4%.
  - Robustness to synthetic depth attenuation and acoustic shadow is better than EchoPrime's. The authors note internal inconsistencies in some headline numbers.
- **Relevance for us:**
  - The JEPA objective beats MAE on ultrasound under a matched budget.
  - Their pretraining augmentations (mild crop and aspect changes, higher fps) are a reference if we run in-domain SSL.

### 2.3 DISCOVR: Self-supervised Learning of Echocardiographic Video Representations via Online Cluster Distillation [V, partial]

- **Reference:** Mishra, Salehi, Saha, Patey, Papageorghiou, Asano, Noble. NeurIPS 2025. arXiv:2506.11777. https://arxiv.org/abs/2506.11777
- **Encoder:** ViT-B with VideoMAE-style tubelets 2×16×16, **64-frame clips at stride 3**.
- **Segmentation:** **Frozen** backbone plus a linear layer and Conv2D upsampling blocks, on CAMUS.
- **Dice:**
  - DISCOVR 0.844;
  - VideoMAE 0.747, MGMAE 0.767, SIGMA 0.759;
  - BYOL-pretrained U-Net 0.816, DeepLabV3 0.819.
- **Relevance for us:**
  - A frozen video-SSL ViT-B with a light decoder can beat CNN segmenters on ultrasound.
  - This paper uses 64-frame clips for echo.
  - V-JEPA is not among its baselines (not checked further).

### 2.4 Seg-JEPA [S]

- **Reference:** Springer chapter (2026). https://link.springer.com/chapter/10.1007/978-981-92-0068-9_7
- **Results [S]:** Chest X-ray TB segmentation, Dice 96.3%. At 1% labels: 91.9% vs 76.3% for MAE.
- **Not verified:** Image-JEPA, not video. Details were not checked.

### 2.5 Gaps

I found no V-JEPA or JEPA segmentation work for lung ultrasound, endoscopy, surgical video or brain MRI. EndoMamba (arXiv:2502.19090) and similar endoscopy video foundation models exist, but I found no evidence that they evaluate V-JEPA. **Our project would be among the first V-JEPA 2.1 dense-prediction applications in medical video.**

---

## 3. Lung ultrasound deep learning

### 3.1 Howell et al., "Deep learning for real-time multi-class segmentation of artefacts in lung ultrasound" [A]

- **Reference:** Ultrasonics 140 (2024) 107251. https://doi.org/10.1016/j.ultras.2024.107251. Accepted manuscript: https://eprints.whiterose.ac.uk/210800/. Code: https://github.com/ljhowell/LUS-Segmentation-RT
- **Task:** Multi-class segmentation (ribs, pleural line, A-lines, B-lines, B-line confluence) on **phantom** images. The model is a lightweight U-Net with an "ultrasound-specific augmentation pipeline" (details not verified).
- **Results:**
  - Mean Dice 0.74 with fewer than 500 training images; up to 33.4 fps.
  - Transfer to small clinical datasets: **Dice 0.48 for simple pleural effusion, 0.32 for consolidation**.
  - A snippet [S] gives 0.25 for the pleural line; this is not in the abstract.
- **Relevance for us:** This is the closest multi-class LUS segmentation reference. Clinical per-class Dice in the 0.3–0.5 range is typical for small datasets.

### 3.2 Roy et al., "Deep Learning for Classification and Localization of COVID-19 Markers in Point-of-Care Lung Ultrasound" [S]

- **Reference:** IEEE TMI 39(8) 2020, 2676–2687. doi:10.1109/TMI.2020.2994459
- **Data:** ICLUS-DB, with 1,431 pixel-annotated frames from 33 patients.
- **Models:** U-Net, U-Net++ and DeepLabv3+, plus an equal-weight ensemble.
- **Result:** Dice for the union of COVID markers rose from 0.64 (U-Net) to **0.75 (ensemble)**.
- **Not verified:** Numbers are from a PMC review (https://pmc.ncbi.nlm.nih.gov/articles/PMC9880989/); the full text was paywalled.
- **Relevance for us:** A similar data scale. Ensembling is a cheap final boost.

### 3.3 Abbasi et al., "Improved A-Line and B-Line Detection in Lung Ultrasound Using Deep Learning with Boundary-Aware Dice Loss" (TransBound-UNet) [V]

- **Reference:** Bioengineering 12(3):311, 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC11939577/
- **Data:** 4,599 LUS images.
- **Model:** ViT-MSN-Small encoder plus a convolutional decoder (23M parameters).
- **Loss:** Dice + λ·boundary-weighted BCE.
- **Training:** Adam, lr 1e-4, batch size 16, 40 epochs, 5-fold cross-validation.
- **Results:** Dice 0.80 with the boundary loss vs 0.79 without. HD 15.1 vs 23.4.
- **Relevance for us:** A boundary term mostly improves the *shape* metric (HD) of line-like artefacts, not Dice. It is low priority unless we report HD.

### 3.4 Hliboký, Bundzel et al., "Benchmarking augmentation to enhance A-line and B-line classification with sparse data" [A]

- **Reference:** PeerJ Comput. Sci. 12:e3436 (2026). https://doi.org/10.7717/peerj-cs.3436. Code: https://github.com/cit-research/Lung-Ultrasound-A-B-lines-classification
- **Authors:** TU Košice and Jessenius Faculty of Medicine. This is very likely the same clinical data source as our APVV data: "physicians labeled approximately every tenth frame".
- **Setup:** Frame classification with ResNet-18 and Inception-V3. They compare resize vs edge padding and several augmentation methods.
- **Results:**
  - A-line F1 improved from 0.69 to 0.86, and B-line F1 from 0.53 to 0.80.
  - Adding historical scans from other probes also helped.
- **Not verified:** The full text returned HTTP 403, so the per-augmentation results are unverified.
- **Relevance for us:** Augmentation was decisive on *our* data source, while we currently use only a horizontal flip. Their best augmentations should be read from the paper (the user may have access).

### 3.5 Related TU Košice lung-sliding work [A/S]

- **Jaščur, Bundzel, Malík, Dzian, Ferenčík, Babič**, "Detecting the Absence of Lung Sliding in Lung Ultrasounds Using Deep Learning", Appl. Sci. 11(15):6976, 2021. https://www.mdpi.com/2076-3417/11/15/6976. Reported [S] 82% sensitivity for absent sliding.
- **Kolárik, Sarnovský, Paralič**, 3D CNN on LUS video for absent lung sliding, Acta Polytechnica Hungarica (2023) [S].
- **Hliboký, Ištoňová, Pituková, Bundzel**, "Deep Learning with Optical Flow for Automated Lung Sliding Detection", Acta Electrotechnica et Informatica 25(4), 2025. https://reference-global.com/article/10.2478/aei-2025-0013. Optical flow input. Best CNN: accuracy 80.8%, F1 73.7% [A].
- **Relevance for us:** Lung sliding present/absent is a *temporal* property. Static or short-context models plateau around 80% on this data source. This explains why longer clips help our sliding classes.

### 3.6 VanBerlo et al., lung sliding via M-mode [S]

- **Reference:** "Automatic Identification of the Lung Sliding Artefact on Lung Ultrasound Examination", NeurIPS 2022 workshop. https://nips.cc/virtual/2022/63423 (later journal version).
- **Method:** B-mode clips converted to M-mode images, then an EfficientNet-B0 classifier.
- **Data:** 2,535 clips from 614 patients.
- **Results:** Sensitivity 0.935, specificity about 0.87, AUC 0.973 on a test set of 124 patients.
- **Relevance for us:** M-mode through the pleural line is the standard temporal representation for sliding. A cheap auxiliary signal for our sliding classes could come from an M-mode or temporal-difference channel.

### 3.7 Qiang et al., "Use video comprehension technology to diagnose ultrasound pneumothorax like a doctor would" [V]

- **Reference:** Frontiers in Physiology 2025. https://www.frontiersin.org/articles/10.3389/fphys.2025.1530808/full
- **Model:** TSM-ResNet50 on B-mode video, with 10 frames sampled over 5 s at 224 px.
- **Data:** 821 clips.
- **Results:** Accuracy 96.9% and F1 0.93, vs F1 0.77 for frame-level ResNet-50 and 0.70 for CNN-LSTM.
- **Relevance for us:** Temporal modelling gives a large gain for pneumothorax-type (sliding) decisions. It also shows that sparse sampling over seconds (about 2 fps) can be sufficient for this signal.

### 3.8 Lucassen et al., "Deep Learning for Detection and Localization of B-Lines in Lung Ultrasound" [A]

- **Reference:** arXiv:2302.07844 (2023). https://arxiv.org/abs/2302.07844
- **Data:** BEDLUS dataset, 1,419 videos from 113 patients, 15,755 B-lines.
- **Results:** Detection AUROC 0.864–0.955. Single-point localization F1 0.65, on par with inter-observer agreement.
- **Key finding:** "The best models use multiple successive frames as input."
- **Relevance for us:** Even for a "static" artefact (B-lines), multi-frame input helps.

### 3.9 Kerdegari et al., "B-Line Detection and Localization in Lung Ultrasound Videos Using Spatiotemporal Attention" [A]

- **Reference:** Appl. Sci. 11(24):11697, 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC7618203/
- **Model:** CNN, spatial attention, BiLSTM, temporal attention. Weakly supervised.
- **Results:** F1 83.2%, localization IoU 69.7%.

### 3.10 Pleural effusion segmentation [A]

- **Attention U-Net (JACMP 2023):** 848 subjects, Dice 0.86 vs 0.82 for U-Net. https://pmc.ncbi.nlm.nih.gov/articles/PMC10795456/
- **nnU-Net with coordinate convolutions** (arXiv:2208.03305): median Dice 0.82 / 0.74 on two datasets, and 0.85 with CoordConv.
- **Relevance for us:** Effusion is the "easy, large" pathology class. With hundreds of patients, Dice above 0.8 is reachable. A low effusion score for us would indicate a data or label issue rather than a model ceiling.

### 3.11 Uchida et al., "Automatic detection of pleural line and lung sliding in lung ultrasonography using CNNs" [V]

- **Reference:** Heliyon 10(15):e34700, 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11336331/
- **Pleural line:** U-Net at 240 px with Dice loss, lr 1e-4, batch size 32, 100 epochs. Augmentation: position, angle, contrast, noise. Dice 0.988 (controlled data).
- **Lung sliding:** A pseudo-M-mode built from the pleural-line ROI over time, classified with VGG, AUC 0.894.

### 3.12 SimLVSeg / UniLVSeg (echo, sparse labels) [V]

- **Reference:** Maani et al., arXiv:2310.00454. https://arxiv.org/abs/2310.00454
- **Setting:** Only 2 frames per video are labelled (ED/ES).
- **Method:**
  - A 2D+t network with the loss **only on annotated frames**.
  - Training clips are sampled around annotated frames.
  - Self-supervised temporal-masking pretraining (60% of frames masked).
- **Best clip settings:** (F = 32, stride 1) for 3D U-Net; (16, 5) for "super-image".
- **Augmentations:** colour jitter, CLAHE, rotation, pad + random crop.
- **Training:** AdamW, lr 3e-4, 70 epochs.
- **Result:** EchoNet-Dynamic Dice 93.3%.
- **Relevance for us:** This is the closest *protocol* analogue: sparse labels in video, with every frame in a clip forwarded and loss on labelled ones. In their ablation, 32 frames at stride 1 was best for the 3D model.

### 3.13 LUS handling of class imbalance

None of the LUS papers I could read in full describes focal or Tversky losses. Howell, Abbasi and Uchida use Dice-type losses. Generic medical references [K]:
- **Focal Tversky:** Abraham & Khan, ISBI 2019, arXiv:1810.07842.
- **Unified Focal loss:** Yeung et al., CMIG 2022, arXiv:2102.04525.
- **nnU-Net:** Isensee et al., Nature Methods 2021. Uses Dice + CE with strong augmentation.

---

## 4. Foundation-model adaptation for small medical segmentation datasets

### 4.1 Baharoon et al., "Evaluating General Purpose Vision Foundation Models for Medical Image Analysis: DINOv2 on Radiology Benchmarks" [V]

- **Reference:** arXiv:2312.02366. https://arxiv.org/abs/2312.02366
- **Encoder:** **Frozen** DINOv2 L/14 and g/14.
- **Decoders:** linear vs a U-Net-style decoder fed by the last 4 blocks.
- **Training:** Dice loss, lr sweep {1e-2, 5e-3, 1e-3, …}, batch size 16.
- **Results:**
  - The **U-Net-style multi-layer decoder beats linear on every dataset**, by about +3 to +18 points.
  - **224 → 448 px** gives large gains (AMOS 0.512 → 0.592; MSD Heart 0.792 → 0.869 for L/14).
  - g/14 beats L/14 at 448 px on CT/MRI organs (AMOS 0.642 vs 0.592).
  - The frozen encoder beats U-Net and TransUNet trained from scratch on AMOS.
  - PEFT was evaluated for classification only.
- **Relevance for us:** This supports both higher input resolution and a multi-layer decoder on a frozen encoder.

### 4.2 DinoDental: Benchmarking DINOv3 for dental image analysis [V]

- **Reference:** arXiv:2603.28297 (2026). https://arxiv.org/abs/2603.28297
- **Head:** UperNet + FCN auxiliary head.
- **Training:** AdamW, lr 3e-4, poly schedule, 20k iterations, batch size 4. The backbone lr multiplier is 0.1 when fine-tuning.
- **LoRA:** **rank 8 on attention and MLP**.
- **Data:** 1.2k–2.7k images per task.
- **Results (DINOv3-L, mIoU):**

| Adaptation | Impacted | Caries |
|---|---|---|
| Frozen | 87.1 | 73.1 |
| Full fine-tune | 89.0 | 78.7 |
| LoRA r = 8 | 89.0 | 78.5 |

- **Findings:**
  - Adaptation matters most on the hardest classes (+5 mIoU on caries).
  - Easy classes gain under 0.5 mIoU.
  - Resolution sweep: the highest resolution (1024) was best.
- **Relevance for us:** LoRA r = 8 on attention and MLP equals full fine-tuning on about 2k images. Gains concentrate on hard classes (for us: B-lines, sliding, atelectasis).

### 4.3 SAMed (Zhang & Liu 2023), arXiv:2304.13785 [A]

- **Method:** LoRA on the SAM ViT encoder plus fine-tuning of the mask decoder, with AdamW and warmup.
- **Result:** Synapse DSC 81.88.
- **Not verified:** LoRA rank and targets.
- https://arxiv.org/abs/2304.13785

### 4.4 Teuber, Archit, Pape, "Parameter Efficient Fine-Tuning of SAM for Biomedical Imaging" [A]

- **Reference:** MIDL 2025, arXiv:2502.00418. https://arxiv.org/abs/2502.00418
- **Finding:** "The placement of PEFT layers is more important for efficiency than the type of layer."
- **Related [S]:** A separate SAM 3 + LoRA study reports LoRA ≥ full fine-tuning on binary tasks.

### 4.5 Dutt et al., "Parameter-Efficient Fine-Tuning for Medical Image Analysis: The Missed Opportunity" [A]

- **Reference:** MIDL 2024, arXiv:2305.08252. https://arxiv.org/abs/2305.08252
- **Scope:** 17 PEFT methods across classification and generation (not segmentation).
- **Finding:** PEFT gains are largest in low-data regimes.

### 4.6 ExPLoRA (Khanna, Irgau, Lobell, Ermon) [A]

- **Reference:** ICML 2025. arXiv:2406.10973. https://arxiv.org/abs/2406.10973
- **Method:** Continue the *self-supervised* pretraining on the new domain. Unfreeze 1–2 blocks and all norms, and put LoRA on the remaining blocks. Then do a supervised (LoRA) fine-tune.
- **Results:** Up to +7.5% linear-probe accuracy under domain shift, with 8–10× less compute than domain-specific pretraining.
- **Relevance for us:** This is a cheap recipe for item 2.1-style in-domain V-JEPA pretraining.

### 4.7 LP-FT (Kumar et al., ICLR 2022, arXiv:2202.10054) [K]

- **Finding:** Fine-tuning distorts pretrained features. Training the head first (linear probe), then fine-tuning, mitigates this.
- **Relevance for us:** We already did this. With about 100 patients the encoder still overfit, which is consistent with Ellis et al. choosing a frozen downstream encoder.

### 4.8 DINO-MVR (Jiang et al., May 2026) [A]

- **Reference:** arXiv:2605.07221. https://arxiv.org/abs/2605.07221
- **Method:** Frozen DINOv3 with MLP probes on the **last 3 blocks**, plus multi-resolution test-time augmentation with entropy-weighted fusion.
- **Results:** Kvasir 0.895, ISIC 0.897, BraTS 0.908 Dice. Five BraTS patients recover 98.4% of the 40-patient performance.
- **Relevance for us:** Multi-scale or flip TTA is a free gain on a frozen encoder.

### 4.9 Ultrasound foundation models (reference points)

- **USFM** (Jiao et al., Medical Image Analysis 96:103202, 2024; arXiv:2401.00153) [A]:
  - Pretrained on 2M+ ultrasound images with spatial-frequency dual masked image modelling.
  - Reports robust segmentation with 20% of the labels.
  - Image-only, not video.
  - https://arxiv.org/abs/2401.00153
- **SAMUS** (Lin et al., arXiv:2309.06824) [A]:
  - SAM with a parallel CNN branch and position/feature adapters, at 256 px.
  - Trained on 30k ultrasound images / 69k masks.
  - Prompt-based, and later auto-prompted (AutoSAMUS).
  - A reviewer reported reproducibility gaps on BUSI [S].
  - https://arxiv.org/abs/2309.06824
- **MedSAM** (Ma et al., Nature Communications 15:654, 2024) [A]:
  - Fine-tuned SAM on 1.57M image–mask pairs across 10 modalities, with box prompts.
  - Prompted, not semantic multi-class. Not directly comparable.
- **EchoCLIP** (Christensen et al., Nature Medicine 2024) [A]:
  - Vision–language model on about 1M echo videos.
  - No segmentation.
  - A reference for the scale of echo foundation models only.
- **USF-MAE** (arXiv:2510.22990): an ultrasound MAE foundation model, not reviewed in detail.

### 4.10 Ultrasound augmentation: Tupper & Gagné, "Revisiting Data Augmentation for Ultrasound Images" [V]

- **Reference:** TMLR 2025. arXiv:2501.13193. https://arxiv.org/abs/2501.13193
- **Setup:** 7 segmentation tasks with a U-Net (EfficientNet-B0), 30 seeds each.
- **Single augmentations, mean Dice change vs no augmentation:**

| Effect | Augmentation | Change |
|---|---|---|
| Helped | **brightness** (the only one that improved every task) | +2.03% |
| Helped | random crop | +0.46% |
| Helped | translate | +0.37% |
| Roughly neutral | zoom, rotate, horizontal flip, gamma, contrast, Gaussian shadow, haze | about 0 |
| Hurt | Gaussian noise | −4.98% |
| Hurt | depth attenuation | −1.40% |
| Hurt | vertical flip | −1.10% |
| Hurt | speckle reduction | −0.80% |

- **TrivialAugment-style combinations:** +0.4% to +9% Dice over no augmentation. Combining the top 4 augmentations beat the single best (+3.28% vs +2.57% mean).
- **Relevance for us:** This gives a concrete, evidence-based augmentation list for our pipeline.

---

## 5. Recommended next experiments (ranked)

These are ranked by expected gain per GPU-hour, given what the literature supports. All keep the frozen V-JEPA 2.1 encoder plus DPT-lite unless stated.

1. **Supervise every annotated frame inside the clip (multi-frame loss).**
   - Our labels sit about every 10th frame. A 32-frame clip therefore contains about 3 annotated frames, and a 64-frame clip about 6. Today we decode only one temporal slot.
   - Change: decode the temporal slots of *all* annotated frames in the clip. For tubelet 2, take the slot ⌊t/2⌋ for each annotated frame. Average the loss over them.
   - Effect: several times more supervision per forward pass at almost no cost.
   - Support: SimLVSeg (loss on all labelled frames in the clip; clips sampled around labels, best F = 32 at stride 1).

2. **V-JEPA 2.1 ViT-L/16 (distilled), frozen, same DPT and clip 32 (then 64).**
   - Feed the 4 hierarchical layers of ViT-L (24 blocks; take its `out_layers_distillation`, which should be [5, 11, 17, 23]; verify in code) with the same lr, epochs and loss.
   - Support: V-JEPA 2.1 Table 11. ViT-B → ViT-L distilled gives +4.7 ADE20K, +6.5 Cityscapes, +5.9 VOC mIoU and NYU RMSE 0.408 → 0.336, the largest frozen-feature gain available. Also Baharoon et al. (larger frozen encoder helps at high resolution).
   - Next: ViT-g (1B) is only +1 to +2 mIoU over ViT-L on ADE20K/Cityscapes and costs about 3× more. Try it only if ViT-L gives a clear gain.

3. **Clip length and stride.**
   - Finish clip 64 at stride 1.
   - Add an equal-compute **clip 32 at stride 2** (same about 6 s of context, half the tokens) to separate "more temporal context" from "denser frames".
   - Do not go beyond 64 frames.
   - Support: V-JEPA 2 (16 → 64 eval frames up to +9.7; no gain beyond 64); the V-JEPA 2.1 cooldown at 64 frames / 384 px; DISCOVR (64 frames, stride 3, for echo); Qiang et al. (about 2 fps sampling sufficient for pneumothorax); Lucassen et al. (multi-frame input helps B-lines).
   - Analysis: report Dice for the sliding classes separately, since they should benefit most (§3.5–3.7).

4. **Ultrasound-appropriate augmentation**, applied identically to all frames of a clip.
   - Use: brightness (±0.2), random crop/translate (crop scale 0.5–1.0 as in EchoJEPA), mild rotation (±10°), contrast/gamma. Optionally use a TrivialAugment-style random choice of 1–2 of these.
   - Keep the horizontal flip.
   - **Avoid** Gaussian noise, vertical flip, depth attenuation and speckle reduction.
   - Support: Tupper & Gagné 2025; Hliboký et al. 2026 on the same TU Košice data source (augmentation raised B-line F1 0.53 → 0.80); SimLVSeg; EchoJEPA.

5. **Input resolution 448 or 512** with RoPE interpolation (`interpolate_rope=True`), using clip 16–32 to stay within memory.
   - Support: V-JEPA 2.1 dense evaluations at 512 px; Baharoon et al. (224 → 448 large gains on frozen DINOv2); DinoDental (highest resolution best).
   - Rationale: thin A-/B-lines and the pleural line occupy few 16-px patches at 384.

6. **LoRA instead of block unfreezing.**
   - Setup: rank 8 (also try 16), on qkv/proj and the MLP of **all** blocks. lr about 1e-4 for LoRA, 1e-3 for the decoder, weight decay 0.01–0.1.
   - Early-stop on validation macro Dice, since our LP-FT overfit after 3–4 epochs.
   - Start from the best frozen configuration.
   - Support: DinoDental (LoRA r = 8 ≈ full fine-tuning; +5 mIoU over frozen on hard classes); SAMed; Dutt et al. (PEFT strongest in low-data regimes); Teuber et al. (layer placement matters more than PEFT type).
   - Expectation: gains concentrated on hard classes. If the gain is under 1 point, keep the encoder frozen, as Ellis and EchoJEPA did.

7. **In-domain continued V-JEPA 2.1 pretraining on all about 344 LUS videos** (labelled + 97 unlabelled, train-split patients only, to avoid test leakage).
   - Use the hub predictor, freeze about 2/3 of the blocks (or ExPLoRA: unfreeze 1–2 blocks + LoRA on the rest), then repeat the frozen DPT probe.
   - Support: Ellis et al. 2025 (CAMUS: +8 Dice with 16 of 24 blocks frozen during in-domain V-JEPA pretraining; largest relative gain at 10% labels); ExPLoRA; EchoJEPA (JEPA > MAE on ultrasound under matched compute).
   - Cost: highest effort (training code for the 2.1 loss is in `app/vjepa_2_1`), but highest upside for the thesis.

8. **Class-imbalance-aware loss.**
   - Compute soft Dice per class only on images where the class is present, or add a presence-weighted term.
   - Try focal Tversky (α = 0.3, β = 0.7, γ = 0.75) for the thin and rare classes (B-lines, A-lines, atelectasis).
   - Support: Abraham & Khan 2019; Yeung et al. 2022. Weak direct LUS evidence: Abbasi's boundary loss improved HD more than Dice.
   - Priority: below the items above.

9. **Free inference-time gains and a sanity ablation.**
   - TTA: horizontal flip, plus multi-scale if resolution allows (DINO-MVR, DINOv2 "+ms").
   - Small ensembles of seeds or configurations (Roy et al.: 0.64 → 0.75 Dice from ensembling).
   - A "last layer only" vs "layers 2/5/8/11" ablation. V-JEPA 2.1 shows only a small multi-layer gain with deep self-supervision. This checks that the ViT-B intermediate norms carry signal.

10. **Baselines for the thesis.**
    - A 2D **nnU-Net** on the same split (Isensee 2021). This is the de-facto medical baseline, and LUS papers use U-Nets (Howell, Roy, Uchida).
    - A frame-wise **DINOv3 ViT-B/L + same DPT** for an "image vs video encoder" comparison (V-JEPA 2.1 Table 8 shows DINOv3 is stronger on image segmentation; our temporal classes are where video should win).
    - Optional: **label propagation** with V-JEPA 2.1 features (V-JEPA 2.1 VOS protocol) to pseudo-label the 9 unannotated frames between labels, then train on them. This is semi-supervised and also tests temporal consistency.

### Settings the literature suggests NOT to bother with

- **Full fine-tuning or unfreezing more blocks.** Our LP-FT already overfit. Ellis, EchoJEPA and DISCOVR all keep the encoder frozen downstream on ultrasound. Where adaptation helps, LoRA r = 8 matches full fine-tuning (DinoDental).
- **Heavy decoders** (Mask2Former, large UperNet). The V-JEPA 2.1 and DINOv2/v3 dense claims rest on linear or DPT heads. No small-medical-data evidence favours Mask2Former, and our DPT-lite is already the multi-layer option that Baharoon et al. found sufficient.
- **Clips longer than 64 frames.** V-JEPA 2 reports no gain beyond 64.
- **VideoMAE / VideoMAE v2 encoders.** They are consistently below V-JEPA and DISCOVR on ultrasound segmentation and classification (Ellis, EchoJEPA, DISCOVR).
- **Gaussian noise, vertical flip, depth-attenuation and speckle-reduction augmentation.** These hurt on average in the 7-task ultrasound benchmark (Tupper & Gagné).
- **Boundary losses for Dice gains.** Only +0.01 Dice in TransBound-UNet. Useful only if Hausdorff distance becomes a reported metric.

---

## 6. Things I could not verify

- PeerJ cs-3436 full text (HTTP 403): the per-augmentation table on the TU Košice data.
- Roy et al. 2020 full text: architecture details.
- V-JEPA 2 probe hyperparameters (appendix table not rendered).
- V-JEPA 2.1 segmentation probe epochs and batch size (not stated in the parsed text).
- SAMed LoRA rank.
- DINOv3 Mask2Former number (secondary source only).
- Whether MedSAM's training set includes lung ultrasound.

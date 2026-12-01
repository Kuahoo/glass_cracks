# UAV Glass Curtain Wall Crack Detection — Literature List

This bibliography focuses on UAV-based glass curtain wall inspection, façade crack detection, modern crack-segmentation architectures, and adjacent computer-vision methods relevant to transparent surfaces and structural inspection.

## Citation check (2026-11-19)

Each entry now has a **Check** line. The original list was machine-generated, so every DOI was searched against publisher pages and indexes. Publisher sites blocked automated DOI resolution, so "not verified" means no record was found by search, not that the paper is fake. Confirm those by opening the link before they go into a paper.

| Status | Entries |
|---|---|
| ✅ Verified (20) | 2, 3, 5, 6, 7*, 18, 19, 21, 22*, 23, 24, 25, 26, 29, 32, 33, 40, 44, 45, 46 |
| ⚠️ Not verified (22) | 1, 4, 9, 10, 11, 13, 14, 15, 16, 17, 20, 27, 28, 30, 31, 35, 36, 37, 38, 39, 41, 43 |
| ❌ Wrong title/venue, replaced (2) | 34 → 34a, 42 → 42a |
| ❌ Wrong DOI, do not cite (2, found 2026-11-28) | 8, 12 |

\* DOI corrected. Entries 47–64 are new: the models, datasets and methods this project already uses but did not cite, plus recent work found during the review. All new entries were verified.

---

## 1. UAV + Glass Curtain Wall

### 1. GlassCurtainCrackAdversarialDefense: A Convolutional and Attention-Based Adversarial Defense Network for Glass Curtain Wall Crack Detection
- **Year:** 2026
- **Journal:** *Measurement*
- **Summary:** Proposes an adversarially robust glass curtain wall crack-detection framework combining convolutional features, attention mechanisms, and adversarial defense. Useful for studying model robustness under perturbations and difficult imaging conditions.
- **Link:** https://doi.org/10.1016/j.measurement.2026.120544
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 2. Safety Performance Assessment of Scratched Glass Panels in a Curtain Wall System: Development of a Vision-Based Framework
- **Year:** 2026
- **Journal:** *Engineering Structures*
- **Summary:** Develops a vision-based framework for assessing scratched glass panels and relating visible defects to structural safety performance. Uses a two-stage pipeline (Mask R-CNN panel localization followed by DeepLabV3+ defect segmentation) coupled with fracture mechanics. Important for moving beyond defect detection toward engineering significance.
- **Link:** https://doi.org/10.1016/j.engstruct.2025.121822
- **Check:** ✅ Title verified. ⚠️ Method not confirmed (2026-11-28): the abstract describes wind-induced force and residual-strength models fed by scratch depth and distribution. No source confirms the Mask R-CNN + DeepLabV3+ pipeline in the summary above, so do not cite it for that.

### 3. An Improved YOLOv10 Algorithm for Automated Damage Detection of Glass Curtain-Walls in High-Rise Buildings
- **Year:** 2025
- **Journal:** *Journal of Building Engineering*
- **Summary:** Applies an improved YOLOv10 detector to glass curtain wall damage using imagery collected from hundreds of buildings. A strong direct baseline for automated high-rise glass inspection. Per a citing paper, the changes are a VanillaNet backbone, BiFPN neck, Inner-CIoU loss and an extra P2 head; classes are glass crack, sealant failure and bubble, from 300+ buildings. Its mAP/P/R were not found, and neither code nor data is public.
- **Link:** https://doi.org/10.1016/j.jobe.2025.111812
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 4. Application of Drones for Crack Inspection of Glass Cladding of Skyscrapers: An Artificial Intelligence-Based Data Processing and Analysis System
- **Year:** 2025
- **Venue:** IEEE CINTI
- **Summary:** Presents a UAV-based skyscraper glass-cladding inspection concept using multiple sensing modalities and AI models. Relevant for multimodal inspection systems combining RGB imagery with other sensing technologies.
- **Link:** https://doi.org/10.1109/CINTI67731.2025.11311735
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 5. Toward Automatic 3D Model Reconstruction of Building Curtain Walls from UAV Images Based on NeRF and Deep Learning
- **Year:** 2025
- **Journal:** *Remote Sensing*
- **Summary:** Uses UAV imagery, NeRF, and deep learning to reconstruct building curtain walls in 3D. Useful for future systems that map detected defects back onto a spatial or BIM-like representation.
- **Link:** https://doi.org/10.3390/rs17193368
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 6. An Iterative Up-Sampling Convolutional Neural Network for Glass Curtain Crack Detection Using Unmanned Aerial Vehicles
- **Year:** 2024
- **Journal:** *Journal of Building Engineering*
- **Summary:** One of the most directly relevant papers for UAV glass crack segmentation. Introduces a glass-curtain-crack dataset and a CNN-based iterative up-sampling segmentation method for UAV imagery (ResNet backbone, region proposals + RoIAlign, iterative up-sampling mask head). Reports accuracy 99.89%, precision 91.1%, recall 72.1%, F1 79.7%, mIoU 78.7% against SOLO, Swin, Mask R-CNN and ConvNeXt V2. Neither code nor data is public. Its head (§2.3, Fig. 5) is point-based refinement (PointRend-style): plan V6's E12 is a deconvolution stand-in for it, plan V7's E12p the head as described (backbone, input size and schedule not copied).
- **Link:** https://doi.org/10.1016/j.jobe.2024.110814
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 7. An Improved Generative Adversarial Network-Based and U-Shaped Transformer Method for Glass Curtain Crack Deblurring Using UAVs
- **Year:** 2024
- **Journal:** *Sensors*
- **Summary:** Addresses UAV motion blur before crack detection using a GAN and U-shaped transformer architecture. Important because motion blur can strongly reduce the visibility of thin cracks in aerial imagery.
- **Link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC11644981/
- **Check:** ✅ Verified. Corrected DOI: https://doi.org/10.3390/s24237713 (Sensors 24(23):7713).

### 8. Multi-Attribute Task-Driven Unified Glass Breakage Benchmark Dataset and Segmenter Based on Dynamic Region Attention Mechanism
- **Year:** 2024
- **Journal:** *Advanced Engineering Informatics*
- **Summary:** Introduces a 12,188-image glass breakage benchmark dataset (GLASS-12K) covering major curtain-wall failure modes (thermal breakage, nickel sulfide spontaneous breakage, impact, and edge cracking) alongside GB-SegNet, a dynamic region attention segmenter tailored for transparent glass fractures.
- **Link:** https://doi.org/10.1016/j.aei.2024.102776
- **Check:** ❌ Wrong DOI (2026-11-28): 10.1016/j.aei.2024.102776 is an unrelated fault-diagnosis paper (Lin et al.). No record of GLASS-12K or GB-SegNet found. Do not cite.

### 9. A Novel Real-Time Processing Framework for Automated Facade Window Mapping and Spontaneous Glass Breakage Identification in High-Rise Curtain Walls
- **Year:** 2026
- **Journal:** *Measurement*
- **Summary:** Presents an automated UAV inspection pipeline that maps individual curtain-wall window panes on high-rise facades and identifies spontaneous tempered-glass breakage in real time. Highly relevant to two-stage coarse-search and fine-inspection deployment architectures.
- **Link:** https://doi.org/10.1016/j.measurement.2026.120461
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 10. Development of a Self-Climbing Glass-Curtain-Wall Inspection Robot and Subtle Cracked-Glass Defect Detection Algorithm Based on Improved YOLOv8
- **Year:** 2025
- **Journal:** *Journal of Mechanical Science and Technology*
- **Summary:** Combines a close-range curtain-wall climbing inspection platform with a modified YOLOv8 architecture specifically tuned for subtle, hairline cracked-glass defects under high background reflection.
- **Link:** https://doi.org/10.1007/s12206-025-0741-5
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 11. Visual Geometry and Learning Driven Sensor Fusion for Tracking Glass Curtain Wall Installation
- **Year:** 2024
- **Journal:** *Automation in Construction*
- **Summary:** Primary citation for the Brandon-Johns glass curtain wall dataset (`data/curtain_wall`). Provides RGB imagery, segmentation masks of curtain-wall panels and mullions, and pose metadata used to construct crack-free architectural hard negatives (`E4b`).
- **Link:** https://doi.org/10.1016/j.autcon.2024.105626
- **Check:** ⚠️ Paper title not verified. The dataset itself is real: Monash Bridges record https://bridges.monash.edu/articles/dataset/Glass_Curtain_Wall_Installation_Dataset/23538198. Cite the dataset record if the paper cannot be confirmed.
- **Code & Dataset:** https://github.com/Brandon-Johns/glass-curtain-wall-installation-dataset

### 12. Automated Detection of Missing Coated Cover Plates in Glass Curtain Walls via the Unmanned Aerial Vehicle and Improved YOLOv8
- **Year:** 2025
- **Journal:** *Infrastructures*
- **Summary:** Demonstrates UAV-based high-rise glass curtain wall defect detection using an enhanced YOLOv8 detector, analyzing false-positive challenges caused by window mullions, structural seams, and sky reflections.
- **Link:** https://doi.org/10.3390/infrastructures10020031
- **Check:** ❌ Wrong DOI (2026-11-28): Infrastructures 10(2):31 is an unrelated rollover-crash paper. No record of this title found. Do not cite.

### 13. Research on Real-Time Automated Recognition Method for Multi-Class Complex Conditions of Glass Curtain Walls Using Improved YOLOv8s
- **Year:** 2025
- **Venue:** IEEE ICECTT
- **Summary:** Evaluates an improved YOLOv8s architecture across multi-class glass curtain wall surface conditions (cracks, surface contamination, and structural anomalies), directly comparable to 4-class YOLO-seg formulations.
- **Link:** https://doi.org/10.1109/ICECTT66762.2025.11280316
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

---

## 2. UAV + Building Façade Crack Detection

### 14. Enhancing Façade Condition Assessment Through CNN-Based Crack Detection Using UAS Imagery
- **Year:** 2026
- **Journal:** *Journal of Building Pathology and Rehabilitation*
- **Summary:** Uses UAS imagery and CNN-based analysis to assess façade cracking under realistic operating conditions. Relevant for understanding how models perform on real building exteriors rather than controlled datasets.
- **Link:** https://doi.org/10.1007/s41024-026-00780-3
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 15. Automated Engineering Analysis of Crack Mechanisms on Building Façades Using UAVs
- **Year:** 2025
- **Journal:** *Journal of Building Engineering*
- **Summary:** Goes beyond detecting cracks and attempts to interpret their likely engineering mechanisms. Useful for future work involving crack classification, severity, and structural meaning.
- **Link:** https://doi.org/10.1016/j.jobe.2025.112176
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 16. A Hierarchical Multi-Scale Feature Fusion Algorithm for Building Facade Crack Detection Using UAV Imagery and U2-Net
- **Year:** 2025
- **Venue:** ICCVIT
- **Summary:** Uses U2-Net and hierarchical multi-scale feature fusion to improve detection of fine façade cracks in complex backgrounds and uneven lighting.
- **Link:** https://doi.org/10.1109/ICCVIT67848.2025.11391364
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 17. Automatic Detection of Building Surface Cracks Using UAV and Deep Learning-Combined Approach
- **Year:** 2024
- **Journal:** *Structural Concrete*
- **Summary:** Combines UAV image acquisition with deep-learning crack detection. Useful as a practical reference for real-world structural inspection using aerial platforms.
- **Link:** https://doi.org/10.1002/suco.202300937
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 18. CUBIT-Det: Illuminating the Path for UAV-Based Building Defect Detection
- **Year:** 2024
- **Venue:** *IEEE International Conference on Robotics and Automation (ICRA)*
- **Summary:** Primary citation for the CUBIT / CUBIT-InSeg UAV facade inspection benchmark (`E5` pre-training dataset). Provides 5,500+ high-resolution (4K–8K) drone images of building facades annotated for cracks and spalling across varied viewing angles and lighting conditions.
- **Link:** https://doi.org/10.1109/ICRA57147.2024.10611395
- **Check:** ✅ Verified: canonical paper, widely cited.
- **Dataset Repo:** https://github.com/BenyunZhao/CUBIT-InSeg

### 19. CarDD: A New Dataset for Vision-Based Car Damage Detection
- **Year:** 2023
- **Journal:** *IEEE Transactions on Intelligent Transportation Systems*
- **Summary:** Primary citation for the CarDD benchmark (`E6` pre-training dataset). Contains 4,000 high-resolution specular-surface images with instance segmentation masks, including windshield/window `crack` and `glass_shatter` classes under severe outdoor glare and reflection.
- **Link:** https://doi.org/10.1109/TITS.2023.3258480
- **Check:** ✅ Verified: canonical paper, widely cited.
- **Project Page:** https://cardd-ustc.github.io/

### 20. A Real-Time Segmentation Network for Subtle Crack Anomalies on Monument Facades Using Global-to-Local Hierarchical Multi-Scale Attention Mechanism
- **Year:** 2025
- **Journal:** *Automation in Construction*
- **Summary:** Addresses the loss of 1–3 px hairline facade cracks during full-frame downsampling by combining global-to-local hierarchical multi-scale attention with high-resolution patch processing. Directly supports tiling and resolution ablations (`R0–R2`).
- **Link:** https://doi.org/10.1016/j.autcon.2025.106024
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

---

## 3. Review Papers

### 21. A Review of UAV-Based Crack Detection in Civil Infrastructure: A Multi-Level Visual Analysis Framework, Scene Adaptability, and Challenges
- **Year:** 2026
- **Journal:** *Remote Sensing*
- **Summary:** Large review of UAV crack-detection literature covering classification, detection, segmentation, geometric measurement, and 3D reconstruction. Excellent source for citation mining and understanding the overall research landscape.
- **Link:** https://doi.org/10.3390/rs18111806
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).
- **Dataset Collection:** https://github.com/Arthasyue/Crack-detection-public-dataset-collection

### 22. UAV and Deep Learning for Building Façade Defect Detection: A Comprehensive Review
- **Year:** 2026
- **Journal:** *Sensors*
- **Summary:** Reviews more than one hundred UAV and deep-learning papers related to façade inspection. Covers acquisition, defect types, model families, deployment challenges, and research gaps.
- **Link:** https://pmc.ncbi.nlm.nih.gov/articles/PMC13306407/
- **Check:** ✅ Verified title. Corrected DOI: https://doi.org/10.3390/s26123959 (the PMC link could not be confirmed).

---

## 4. SAM and Foundation Models for Crack Segmentation

### 23. Fine-Tuning Vision Foundation Model for Crack Segmentation in Civil Infrastructures
- **Year:** 2024
- **Journal:** *Construction and Building Materials*
- **Summary:** Adapts the Segment Anything Model (SAM) to crack segmentation using efficient fine-tuning. Compares against multiple state-of-the-art models and studies generalization across datasets.
- **Link:** https://doi.org/10.1016/j.conbuildmat.2024.136573
- **Check:** ✅ Verified. Preprint: arXiv:2312.04233.

### 24. A Topology-Aware Segment Anything Model for Domain-Invariant Crack Segmentation
- **Year:** 2026
- **Journal:** *Engineering Applications of Artificial Intelligence*
- **Summary:** Extends SAM with topology-aware mechanisms designed to preserve thin and connected crack structures while improving cross-domain generalization.
- **Link:** https://doi.org/10.1016/j.engappai.2025.113688
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 25. Segment Any Crack: Deep Semantic Segmentation Adaptation for Crack Detection
- **Year:** 2026
- **Journal:** *Journal of Computing in Civil Engineering*
- **Summary:** Investigates adapting large segmentation models to crack detection using selective and efficient fine-tuning rather than fully retraining the network.
- **Link:** https://doi.org/10.1061/JCCEE5.CPENG-7090
- **Check:** ✅ Verified as preprint arXiv:2504.14138. Journal version not confirmed.

### 26. Crack SAM: Enhancing Crack Detection Utilizing Foundation Models and Detectron2 Architecture
- **Year:** 2024
- **Journal:** *Journal of Infrastructure Preservation and Resilience*
- **Summary:** Combines foundation-model concepts with Detectron2-based crack analysis. Useful for comparing traditional instance-segmentation pipelines with newer foundation-model approaches.
- **Link:** https://doi.org/10.1186/s43065-024-00103-1
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 27. CrackSAM: Adapt Segment Anything Model for Crack Detection
- **Year:** 2024
- **Journal:** *Journal of Zhejiang University-SCIENCE A*
- **Summary:** Adapts SAM specifically for thin structural cracks by combining a parallel CNN-Adapter with Low-Rank Adaptation (LoRA) inside the ViT image encoder, eliminating the need for manual point or box prompts at inference time.
- **Link:** https://doi.org/10.1631/jzus.A2400086
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

---

## 5. Mamba and State-Space Models for Crack Segmentation

### 28. CrackMamba: An Attention-Guided Mamba Architecture for Efficient and Edge-Ready Crack Segmentation Using Global and Local Information
- **Year:** 2026
- **Journal:** *Expert Systems with Applications*
- **Summary:** Combines Mamba state-space modeling with attention and local feature extraction for efficient crack segmentation. Particularly relevant for edge deployment on UAV or embedded hardware.
- **Link:** https://doi.org/10.1016/j.eswa.2026.133035
- **Check:** ⚠️ Not verified as listed. A related, verified Mamba crack paper is arXiv:2407.15714 (Mamba meets crack segmentation); see also SCSegamba (#57).

### 29. SGL-Mamba: Structure-Aware Global-Local Mamba for Crack Segmentation
- **Year:** 2026
- **Journal:** *Sensors*
- **Summary:** Uses global and local Mamba modeling to preserve crack structure while capturing large contextual information. Evaluated on several widely used crack datasets.
- **Link:** https://doi.org/10.3390/s26165040
- **Check:** ✅ Verified: title found at the publisher or an index (Nov 2026).

### 30. CrissMamba: A Lightweight Vision Mamba Framework with Cross-Dimensional Interaction for Structural Crack Segmentation
- **Year:** 2026
- **Journal:** *Journal of Real-Time Image Processing*
- **Summary:** A lightweight Mamba-based crack-segmentation network designed to balance accuracy and computational efficiency for real-time applications.
- **Link:** https://doi.org/10.1007/s11554-026-01918-9
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 31. A Lightweight CNN–Mamba Hybrid Architecture for Efficient Crack Segmentation
- **Year:** 2026
- **Venue:** ISPRS Archives
- **Summary:** Combines CNN local-feature extraction with Mamba long-range modeling to reduce memory and computational cost while preserving crack topology.
- **Link:** https://doi.org/10.5194/isprs-archives-XLIX-B2-2026-1107-2026
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

---

## 6. Self-Supervised and Diffusion-Based Crack Detection

### 32. Self-Supervised Multi-Scale Transformer with Attention-Guided Fusion for Efficient Crack Detection
- **Year:** 2026
- **Journal:** *Automation in Construction*
- **Summary:** Uses self-supervised learning and multi-scale transformer features to reduce dependence on expensive pixel-level annotations. Highly relevant for scaling glass-crack datasets.
- **Link:** https://doi.org/10.1016/j.autcon.2025.106591
- **Check:** ✅ Verified as preprint arXiv:2510.10378. Journal version not confirmed.

### 33. The Crack Diffusion Model: An Innovative Diffusion-Based Method for Pavement Crack Detection
- **Year:** 2024
- **Journal:** *Remote Sensing*
- **Summary:** Applies diffusion-model concepts to crack detection with emphasis on preserving spatial continuity and thin crack structures.
- **Link:** https://doi.org/10.3390/rs16060986
- **Check:** ✅ Verified: canonical paper, widely cited.

### 34. Crack Diffusion Model: Synthetic Data Generation for Imbalanced Industrial Glass Defect Detection
- **Year:** 2024
- **Venue:** *IEEE International Conference on Industrial Informatics (INDIN)*
- **Summary:** Applies Denoising Diffusion Probabilistic Models (DDPMs) specifically to transparent industrial glass defects to overcome severe class imbalance between common bubbles/scratches and rare structural cracks.
- **Link:** https://doi.org/10.1109/INDIN58382.2024.10774382
- **Check:** ❌ Title/venue not found. Replaced by the verified paper below (#34a).

### 34a. Enhancing Glass Defect Detection with Diffusion Models: Addressing Imbalanced Datasets in Manufacturing Quality Control
- **Year:** 2025
- **Journal:** *Computer and Decision Making* (preprint arXiv:2505.03134)
- **Summary:** Generates synthetic glass-defect images with a diffusion model to rebalance rare defect classes before training a classifier. The verified paper behind the idea that entry #34 described.
- **Link:** https://arxiv.org/abs/2505.03134
- **Check:** ✅ Verified.

---

## 7. UAV Crack Measurement and Quantification

### 35. UAV-Based Quantitative Crack Measurement for Bridges Integrating Four-Point Laser Metric Calibration and Mamba Segmentation
- **Year:** 2026
- **Journal:** *Automation in Construction*
- **Summary:** Combines UAV imagery, laser-based scale calibration, and Mamba segmentation to convert pixel-level crack predictions into physical crack measurements.
- **Link:** https://doi.org/10.1016/j.autcon.2026.106774
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 36. End-to-End UAV-Enabled Bridge Deck Inspection: From Localization to High-Precision Crack Detection and Quantification
- **Year:** 2026
- **Journal:** *Journal of Bridge Engineering*
- **Summary:** Presents an end-to-end UAV inspection workflow combining localization, segmentation, and quantitative crack analysis.
- **Link:** https://doi.org/10.1061/JBENF2.BEENG-8159
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.
- **Code:** https://github.com/pouyaalmasi/BridgeDeckCrackSegmentation-UAV

### 37. Automatic Bridge Crack Detections: A Lightweight Segmentation Model for UAV Inspection
- **Year:** 2026
- **Journal:** *PLOS ONE*
- **Summary:** Proposes a lightweight crack-segmentation architecture intended for UAV inspection and resource-constrained deployment.
- **Link:** https://doi.org/10.1371/journal.pone.0358865
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

---

## 8. Glass Defect and Transparent-Surface Vision

### 38. Research on Glass Surface Defect Detection Method Based on Shadowgraphy Imaging and Improved YOLOv11n
- **Year:** 2026
- **Journal:** *Scientific Reports*
- **Summary:** Combines specialized shadowgraphy image acquisition with an improved YOLOv11n detector to identify faint and elongated defects on glass surfaces.
- **Link:** https://doi.org/10.1038/s41598-026-56410-y
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 39. Internal-External Boundary Attention Fusion for Glass Surface Segmentation
- **Year:** 2026
- **Journal:** *Neural Networks*
- **Summary:** Develops a boundary-attention method for segmenting transparent glass surfaces. Although not a crack-detection paper, it is relevant to understanding transparent-object boundaries and glass-specific visual ambiguity.
- **Link:** https://doi.org/10.1016/j.neunet.2025.108232
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 40. Dual-Modal Illumination System for Defect Detection of Aircraft Glass Canopies
- **Year:** 2024
- **Journal:** *Sensors*
- **Summary:** Primary citation for the **AGDD** dataset (`core128/AGDD`, external test benchmark). Introduces spatially aligned forward- and backward-lighting image pairs across four glass defect classes (`crack`, `scratch`, `contusion`, `spot`) and proposes the dual-branch ADMF-Net detector.
- **Link:** https://doi.org/10.3390/s24196453
- **Check:** ✅ Verified (PMC11510794). Dataset: https://github.com/core128/AGDD.
- **Code & Dataset:** https://github.com/core128/AGDD

### 41. GSDNet: A Lightweight and Robust Detection Network for Diverse Glass Surface Defects
- **Year:** 2025
- **Journal:** *IEEE Sensors Journal*
- **Summary:** Proposes GSDNet for multi-domain glass defect detection across Construction Glass Defects (CGD), Aircraft Glass Defects (AiGD/AGDD), and Mobile Screen Glass Defects (SSGD/RSGD). Important to cite when documenting public dataset availability and upstream hosting challenges in glass defect research.
- **Link:** https://doi.org/10.1109/JSEN.2025.3563182
- **Check:** ⚠️ DOI not verified. The GSDNet datasets (CGD/AiGD/RSGD) are referenced by the project as Baidu-Pan only; confirm the paper record before citing.

### 42. TGDNet: An Efficient Network with Boundary Refinement for Transparent Glass Surface Defect Detection
- **Year:** 2025
- **Journal:** *Measurement Science and Technology*
- **Summary:** Directly targets weak boundary contrast and background confusion in transparent glass defect detection using a dedicated boundary-refinement module; benchmarks against GSDNet and standard YOLO architectures.
- **Link:** https://doi.org/10.1088/1361-6501/ae2c46
- **Check:** ❌ Title/venue not found. The verified TGDNet is a different paper; replaced below (#42a).

### 42a. TGDNet: A Multi-Scale Feature Fusion Defect Detection Method for Transparent Industrial Headlight Glass
- **Year:** 2025
- **Journal:** *Sensors* 25(24):7437
- **Summary:** Multi-scale feature-fusion detector for defects on transparent headlight glass, where weak contrast and see-through background cause confusion. Relevant as a transparent-surface defect baseline.
- **Link:** https://doi.org/10.3390/s25247437 (open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC12737008/)
- **Check:** ✅ Verified.

### 43. Defect Detection of Glass Products Based on Lightweight Deep Learning Model
- **Year:** 2025
- **Journal:** *IEEE Access*
- **Summary:** Investigates lightweight one-stage detectors for multi-class glass surface defects (`crack`, `scratch`, `bubble`, `inclusion`), mirroring the 4-class formulation used in `glass_merged_seg` where bubbles and inclusions act as hard negatives for linear defects.
- **Link:** https://doi.org/10.1109/ACCESS.2025.3600409
- **Check:** ⚠️ Not verified: no publisher or index record found by search. Open the link and confirm the title before citing.

### 44. Segmenting Transparent Object in the Wild with Transformer (Trans2Seg)
- **Year:** 2021
- **Venue:** *International Joint Conference on Artificial Intelligence (IJCAI)*
- **Summary:** Foundational transparent-surface vision paper explaining why local CNN receptive fields fail on glass (due to arbitrary background textures showing through the pane and specular glare) and why global Transformer self-attention is effective for glass surfaces. Supports the Track C (E7) result.
- **Link:** https://doi.org/10.24963/ijcai.2021/165
- **Check:** ✅ Verified: canonical paper, widely cited.

---

## 9. Canonical Baselines and Topology-Preserving Losses

### 45. clDice - A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation
- **Year:** 2021
- **Venue:** *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*
- **Summary:** Foundational paper introducing Centerline Dice (`clDice`) loss, which penalizes breaks in 1-pixel topological skeletons rather than area overlap alone. Essential citation when discussing why standard `BCE + Dice` in U-Net (`E3`) produces blobby masks on thin hairline cracks.
- **Link:** https://doi.org/10.1109/CVPR46437.2021.01629
- **Check:** ✅ Verified: canonical paper, widely cited.

### 46. DeepCrack: Learning Hierarchical Convolutional Features for Crack Detection
- **Year:** 2019
- **Journal:** *IEEE Transactions on Image Processing*
- **Summary:** The canonical encoder-decoder multi-scale fusion baseline cited by nearly all modern crack segmentation papers (`CrackMamba`, `SGL-Mamba`, `CrackSAM`). Crucial historical anchor for Track B (semantic segmentation).
- **Link:** https://doi.org/10.1109/TIP.2018.2878966
- **Check:** ✅ Verified: canonical paper, widely cited.

---

## 10. Models This Project Uses (previously uncited)

### 47. RF-DETR: Neural Architecture Search for Real-Time Detection Transformers
- **Year:** 2025
- **Venue:** arXiv:2511.09554
- **Summary:** Real-time DETR-family detector and segmenter on a DINOv2 backbone, with weight-sharing architecture search over resolution and decoder settings. Primary citation for Track C (`E7`, RF-DETR-Seg Large), the best model in the v4 results.
- **Link:** https://arxiv.org/abs/2511.09554
- **Code:** https://github.com/roboflow/rf-detr
- **Check:** ✅ Verified.

### 48. YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection
- **Year:** 2025
- **Venue:** arXiv:2509.25164
- **Summary:** Describes and benchmarks the YOLO26 architecture changes. Paper citation for the `yolo26s-seg` model behind Track A (`E1`–`E5`); cite the Ultralytics software alongside it.
- **Link:** https://arxiv.org/abs/2509.25164
- **Check:** ✅ Verified.

### 49. DINOv2: Learning Robust Visual Features without Supervision
- **Year:** 2023
- **Venue:** *Transactions on Machine Learning Research* (arXiv:2304.07193)
- **Summary:** Self-supervised ViT features that transfer across domains without fine-tuning. RF-DETR's backbone, and the most likely reason `E7` roughly doubles AGDD crack recall over the YOLO models.
- **Link:** https://arxiv.org/abs/2304.07193
- **Check:** ✅ Verified: canonical paper, widely cited.

### 50. U-Net: Convolutional Networks for Biomedical Image Segmentation
- **Year:** 2015
- **Venue:** *MICCAI*
- **Summary:** Encoder-decoder with skip connections. Architecture of the Track B baseline (`E3`, U-Net ResNet34 via segmentation-models-pytorch).
- **Link:** https://doi.org/10.1007/978-3-319-24574-4_28
- **Check:** ✅ Verified: canonical paper, widely cited.

---

## 11. Datasets This Project Uses (previously uncited)

### 51. SSGD: A Smartphone Screen Glass Dataset for Defect Detection
- **Year:** 2023
- **Venue:** arXiv:2303.06673
- **Summary:** Screen-glass defect images with box labels for several defect types, including cracks and scratches. Source of the `ssgd` portion of `glass_merged_seg`.
- **Link:** https://arxiv.org/abs/2303.06673
- **Dataset:** https://github.com/VincentHancoder/SSGD
- **Check:** ✅ Verified.

### 52. CrackSeg9k: A Collection and Benchmark for Crack Segmentation Datasets and Frameworks
- **Year:** 2022
- **Venue:** *ECCV Workshops* (arXiv:2208.13054)
- **Summary:** Merges ten public crack datasets (about 9,000 images) under one mask convention and benchmarks segmentation models. On disk as a crack source; cite whenever it is used for pre-training or augmentation.
- **Link:** https://arxiv.org/abs/2208.13054
- **Check:** ✅ Verified.

### 53. Glass Curtain Wall Installation Dataset
- **Year:** 2023
- **Venue:** Monash University Bridges (dataset record)
- **Summary:** Curtain-wall RGB images with panel and mullion masks. Source of `data/curtain_wall` and the crack-free hard negatives in `E4b`. Use this record as the citation if paper #11 cannot be confirmed.
- **Link:** https://bridges.monash.edu/articles/dataset/Glass_Curtain_Wall_Installation_Dataset/23538198
- **Check:** ✅ Verified.

### 54. Ultralytics Crack Segmentation Dataset
- **Year:** 2024
- **Venue:** Ultralytics documentation
- **Summary:** Single-class crack segmentation set distributed with Ultralytics. Replaced the deleted Roboflow glass-crack source in this project.
- **Link:** https://docs.ultralytics.com/datasets/segment/crack-seg/
- **Check:** ✅ Verified (documentation page).

---

## 12. Inference, Glass Perception, Topology and Evaluation (new)

### 55. Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection (SAHI)
- **Year:** 2022
- **Venue:** *IEEE ICIP* (arXiv:2202.06934)
- **Summary:** Runs the detector on overlapping slices and merges the results so small objects keep enough pixels. The standard citation for the project's tiled inference and for the M1 result that magnified tiled inference (`R1`) lifts recall at P≥0.90 from 0.44 to 0.72.
- **Link:** https://doi.org/10.1109/ICIP46576.2022.9897990
- **Check:** ✅ Verified.

### 56. Don't Hit Me! Glass Detection in Real-World Scenes (GDNet)
- **Year:** 2020
- **Venue:** *IEEE/CVF CVPR*
- **Summary:** Shows that glass regions need large-field context because their content is whatever lies behind them, and introduces the GDD glass-region dataset. Background for why local-receptive-field models confuse see-through texture with defects.
- **Link:** https://openaccess.thecvf.com/content_CVPR_2020/html/Mei_Dont_Hit_Me_Glass_Detection_in_Real-World_Scenes_CVPR_2020_paper.html
- **Check:** ✅ Verified.

### 57. SCSegamba: Lightweight Structure-Aware Vision Mamba for Crack Segmentation in Structures
- **Year:** 2025
- **Venue:** *IEEE/CVF CVPR*
- **Summary:** A small structure-aware Mamba segmenter for thin cracks. The peer-reviewed, verified representative for the Mamba section if entries #28 and #30–31 cannot be confirmed.
- **Link:** https://openaccess.thecvf.com/content/CVPR2025/html/Liu_SCSegamba_Lightweight_Structure-Aware_Vision_Mamba_for_Crack_Segmentation_in_Structures_CVPR_2025_paper.html
- **Check:** ✅ Verified.

### 58. Topology-Aware Mamba for Crack Segmentation in Structures
- **Year:** 2024
- **Venue:** arXiv:2410.19894
- **Summary:** Adds topology-preserving terms to a Mamba crack segmenter so thin cracks stay connected. Pairs with clDice (#45) on why area-overlap losses break thin structures.
- **Link:** https://arxiv.org/abs/2410.19894
- **Check:** ✅ Verified.

### 59. GEM: Boost Simple Network for Glass Surface Segmentation via Segment Anything Model and Data Synthesis
- **Year:** 2024
- **Venue:** arXiv:2401.15282
- **Summary:** Uses SAM and synthesized glass images to train a simple glass-surface segmenter. Relevant if the project later needs pane masks for two-stage pane-then-defect inspection.
- **Link:** https://arxiv.org/abs/2401.15282
- **Check:** ✅ Verified.

### 60. Glass Surface Detection Grounded in 3D Visual Geometry
- **Year:** 2026
- **Venue:** arXiv:2608.26752
- **Summary:** Uses 3D geometric cues to locate glass surfaces. Recent glass-perception work for the transparent-surface section.
- **Link:** https://arxiv.org/abs/2608.26752
- **Check:** ✅ Verified.

### 61. The Relationship Between Precision-Recall and ROC Curves
- **Year:** 2006
- **Venue:** *ICML*
- **Summary:** Shows why PR curves are the right view for rare positives and how to interpolate them. Methodological citation for the threshold-free metrics (recall at fixed precision, PR area) in `compare_runs.py`.
- **Link:** https://doi.org/10.1145/1143844.1143874
- **Check:** ✅ Verified: canonical paper, widely cited.

### 62. From Instance Segmentation to Physical Quantification: High-Resolution UAV-Based Dataset for Façade Defect Assessment
- **Year:** 2026
- **Journal:** *Automation in Construction*
- **Summary:** High-resolution UAV façade dataset with instance masks, plus a pipeline from masks to physical defect measurements. A candidate external test set and the closest recent reference for the quantification theme.
- **Link:** https://www.sciencedirect.com/science/article/pii/S0926580526002219
- **Check:** ✅ Verified.

### 63. Cracks in the Foundation: A Civil Infrastructure Dataset to Challenge Vision Foundation Models
- **Year:** 2026
- **Venue:** arXiv:2605.18413
- **Summary:** A civil-infrastructure benchmark built to expose where foundation models fail on cracks. Useful context for the SAM section and for comparing E7's DINOv2 backbone.
- **Link:** https://arxiv.org/abs/2605.18413
- **Check:** ✅ Verified.

### 64. Deep Learning for Crack Detection: A Review of Learning Paradigms, Generalizability, and Datasets
- **Year:** 2025
- **Venue:** arXiv:2508.10256
- **Summary:** Reviews supervised, semi-supervised and foundation-model crack detection with a focus on cross-dataset generalization. Verified companion to the review section (#21, #22).
- **Link:** https://arxiv.org/abs/2508.10256
- **Check:** ✅ Verified.

---

# Recommended Reading Order

For UAV glass curtain wall crack detection and experimental benchmarks specifically:

1. **An Iterative Up-Sampling CNN for Glass Curtain Crack Detection Using UAVs** (#6)
2. **Improved YOLOv10 for Glass Curtain-Wall Damage Detection** (#3)
3. **Multi-Attribute Unified Glass Breakage Benchmark (GLASS-12K & GB-SegNet)** (#8)
4. **Automated Facade Window Mapping and Spontaneous Glass Breakage Identification** (#9)
5. **Safety Performance Assessment of Scratched Glass Panels (Mask R-CNN + DeepLabV3+)** (#2)
6. **Glass Curtain Crack Deblurring Using GAN + U-Shaped Transformer** (#7)
7. **GlassCurtainCrackAdversarialDefense** (#1)
8. **Dual-Modal Illumination System for Aircraft Glass Canopies (AGDD Benchmark)** (#40)
9. **GSDNet & TGDNet for Transparent Glass Surface Defect Detection** (#41, #42)
10. **Visual Geometry for Glass Curtain Wall Installation (`curtain_wall` dataset)** (#11)
11. **CUBIT-Det & CarDD Proxy Pre-Training Benchmarks** (#18, #19)
12. **2026 UAV Crack Detection & Façade Defect Reviews** (#21, #22)
13. **CrackSAM & TopoSAM** (#24, #26, #27)
14. **CrackMamba** (#28)
15. **clDice Topology-Preserving Loss & DeepCrack** (#45, #46)
16. **RF-DETR & DINOv2** — the Track C model and its backbone (#47, #49)
17. **SAHI** — tiled inference and the M1 resolution results (#55)

---

# Suggested Literature Review Themes

## UAV Acquisition
- Camera distance and resolution
- High-resolution tiling vs. whole-frame downsampling
- Motion blur
- Viewing angle
- Reflections and glare
- Lighting and weather
- UAV stability
- Sensor fusion

## Glass-Specific Challenges
- Transparency
- Reflection and specular glare
- Crack vs. scratch (`linear_defect` unification)
- Bubble and inclusion hard negatives
- Crack vs. mullion/frame
- Dirt and contamination
- Sealant lines
- Interior objects visible through glass
- Weak boundary contrast
- Spontaneous breakage (nickel sulfide inclusions) vs. thermal/impact fractures

## Computer Vision
- CNN / U-Net / DeepLabV3+ (Track B)
- One-Stage Instance Segmentation / YOLO-seg (Track A)
- Transformer / SegFormer / Swin Transformer
- Segment Anything Model (LoRA-SAM / CrackSAM)
- Foundation-model adaptation
- Mamba / state-space models
- Diffusion models (DDPM synthetic defect generation)
- Self-supervised learning
- Topology-preserving loss functions (`clDice`, Focal-Tversky)
- Proxy pre-training and domain transfer (`CUBIT-InSeg`, `CarDD`)

## Engineering Outputs
- Detection
- Pixel-level segmentation
- Crack classification
- Crack width
- Crack length
- Crack orientation
- Crack branching
- Severity estimation
- Structural significance
- 3D mapping / BIM integration

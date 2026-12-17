# Credits, licensing and citations

## PDS Jena contribution

Mohammad Soltaninezhad, Ravi-Teja Vulchi, Jawad Kamran, Shuxia Guo and Thomas Bocklitz. *Hybrid FFT-Tuneformer with μIQA-AFAS*. Microscopy Hackathon 3, Challenge 3.25, 17 December 2026.

The PDS Jena contribution includes the μIQA-AFAS policies, the FFT-Tuneformer models, the benchmark integration and the reported measurements. The team acknowledges the organizers of the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), the challenge contributors, SEM-FASTGym maintainers and every external image provider.

This archive does not assign a new license to the original team code or learned weights. Contact the PDS Jena team at [thomas.bocklitz@uni-jena.de](mailto:thomas.bocklitz@uni-jena.de) for reuse terms. The upstream MIT license below applies to the identified upstream material. Each third-party dataset and library retains its respective terms.

## SEM-FASTGym

Kevin Zhang, Magnus Ma, Luke Menezes, Yutong Liu, Yin Zhu, Masha Stanko, Zhi Yi Wang, Dian Yu, Jane Howe and Jason Hattrick-Simpers. *SEM-FASTGym: Dataset and Reinforcement Learning Agent for Focus and Astigmatism Correction on Scanning Electron Microscope*. Version 1.0.0, 2026. [Software](https://github.com/zzy-kevin/SEM-FASTGym) · [Dataset](https://doi.org/10.5281/zenodo.25042491) · [Citation file](licenses/SEM-FASTGym-CITATION.cff).

- The upstream project publishes its code under the [MIT license](licenses/SEM-FASTGym-LICENSE). This archive preserves its notice. The authors supplied the released PPO actor and metadata in `checkpoints/policy.onnx` and `checkpoints/deploy_meta.json`.
- `sem_fastgym/`, `scripts/`, `configs/deploy_all40.json` and `configs/folds_cv5.json` contain the upstream components required here, including beam calibrations. Packaging uses a lightweight initializer, extracts the original observation builder, retains the PPO deployment plotting helpers, checks the dataset inventory before and after extraction, updates command examples and defers the optional ONNX export imports. The history oracle and policy layout derive from the upstream imitation baseline.
- The V1.0 micrographs are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project computes features, simulates margin frames and creates training-only augmentations. Original image files are obtained separately.

## External materials

The [complete manifest](data/external.csv) identifies all 13 files, including every relevant ZIP member, URL, source checksum, author attribution, crop coordinate and calibration assignment. The renderer crops the original images and simulates focus and stigmation changes with noise. Neither original nor rendered external images are bundled.

- Nicola Angeli / MUSE, Science Museum of Trento, in cooperation with Wikimedia Italia. [Butterfly wings](https://commons.wikimedia.org/wiki/File:Butterfly_wings_5000x_-_SEM_MUSE.tif) and [human hair](https://commons.wikimedia.org/wiki/File:Human_hair_2000X_-_SEM_MUSE.tif), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- M. Klinkmüller, H. Kemnitz, G. Schreurs and M. Rosenau. [GFZ SEM imagery](https://doi.org/10.5880/GFZ.4.1.2016.004), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The eight files are 01BE03D.TIF, 13KO02L.TIF, 15GF01L.TIF, 15GF02L.TIF, 18GF01L.TIF, 18GF04D.TIF, 19GF01L.TIF and 19GF02D.TIF.
- Daria Arkhipova, Daniil Boiko, Aleksandr Oganov, Alexey Kashin, Evgeniy Gordeev and Valentine Ananikov. [Image dataset for molecular/morphology benchmarking, fractal pattern and hierarchical morphology recognition](https://doi.org/10.6084/m9.figshare.31281778.v2), version 2. QPS source terms were unspecified in the retrieved metadata. Consult the provider before use or redistribution.

## Methods and software

The contrastive objective adapts Khosla et al., [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362), NeurIPS 2020, to signed microscope states and movements. The baseline uses proximal policy optimization as described by Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.

The implementation uses PyTorch, OpenCV, NumPy, pandas, SciPy, scikit-learn, Pillow and Matplotlib. The PPO fitting workflow additionally uses Gymnasium, Stable-Baselines3 and ONNX tooling. These packages are installed separately using the accompanying requirements files.

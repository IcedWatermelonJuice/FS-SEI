<p align="center"><img src="https://github.com/IcedWatermelonJuice/IcedWatermelonJuice/blob/main/FocusLab_Logo.png?raw=true" alt="FocusLab" width="360"></p>

# 📢 FS-SEI Based on PSPD
<p align="center">
  <img alt="python 3.7" src="https://img.shields.io/badge/python-3.7-blue">
  <img alt="pytorch 1.10.2" src="https://img.shields.io/badge/pytorch-1.10.2-blue">
  <img alt="torchvision 0.11.3" src="https://img.shields.io/badge/torchvision-0.11.3-blue">
  <img alt="numpy 1.21.5" src="https://img.shields.io/badge/numpy-1.21.5-blue">
  <img alt="scikit-learn 1.0.2" src="https://img.shields.io/badge/scikit--learn-1.0.2-blue">
</p>

* The code corresponds to our paper "[Enhanced Few-Shot Specific Emitter Identification via Phase Shift Prediction and Decoupling](https://ieeexplore.ieee.org/document/10614374)".
* This is the journal version of the [conference paper](https://ieeexplore.ieee.org/document/10419686/) and an improvement and upgrade of the [RFD](https://github.com/IcedWatermelonJuice/FS-SEI/tree/main/Rotation-Feature-Decoupling) project.
* If you find our project helpful for your research, please consider citing our work. Thank you!
```
@ARTICLE{10614374,
  author={Xu, Lai and Fu, Xue and Wang, Yu and Zhang, Qianyun and Zhao, Haitao and Lin, Yun and Gui, Guan},
  journal={IEEE Transactions on Cognitive Communications and Networking}, 
  title={Enhanced Few-Shot Specific Emitter Identification via Phase Shift Prediction and Decoupling}, 
  year={2025},
  volume={11},
  number={1},
  pages={145-155},
  keywords={Task analysis;Feature extraction;Physical layer;Clustering algorithms;Authentication;Estimation;Wireless communication;Specific emitter identification (SEI);few-shot learning;self-supervised learning;rotation prediction},
  doi={10.1109/TCCN.2024.3435886}}
```

# 📫 Contact
- Mail: [xulai@njupt.edu.cn](mailto:xulai@njupt.edu.cn)

# 🎯 Deployment
* `pretext.py` is used for pretraining. For example , you can execute `python pretrain.py -e ResNet18 ` to get a pretrained encoder.

* `finetune.py` is used for finetuning. For example , you can execute `python finetune.py -e ResNet18 -s 5 ` to finetune the encoder and train a classifier for 5-shot case.  If you want to artificially add noise of a specified SNR (e.g. 10dB) during the test phase, you can execute `python finetune.py -e ResNet18 -s 5 --snr 10`.

* The usage of `baseline.py` is similarly to `finetune.py`.

# 🏗️ Framework
![Framework of FS-SEI Method Using PSPD](./fig/framework.svg)

# 💽 Datasets
* The dataset we used is from [https://genesys-lab.org/oracle](https://genesys-lab.org/oracle).
* We cut this 16-class Wi-Fi dataset into 2 different datasets. Specifically, we divide the first 10 classes as
  an auxiliary dataset for pretext task, and the last 6 classes as a few-shot dataset for downstream task.
* Info of the dataset is displayed in the `Subsection A` of `Section V` in our paper.

# 🏆 Performance
* The performance of our method is demonstrated in `Subsection B` to `Subsection G` of `Section V` in our paper.



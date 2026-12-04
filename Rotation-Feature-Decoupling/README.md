<p align="center"><img src="https://github.com/IcedWatermelonJuice/IcedWatermelonJuice/blob/main/FocusLab_Logo.png?raw=true" alt="FocusLab" width="360"></p>

# 📢 FS-SEI Based on RFD
<p align="center">
  <img alt="python 3.8" src="https://img.shields.io/badge/python-3.8-blue">
  <img alt="pytorch 1.11.0" src="https://img.shields.io/badge/pytorch-1.11.0-blue">
  <img alt="numpy 1.21.5" src="https://img.shields.io/badge/numpy-1.21.5-blue">
  <img alt="scikit-learn 1.0.2" src="https://img.shields.io/badge/scikit--learn-1.0.2-blue">
</p>

* The code corresponds to our pape "[Few-Shot Specific Emitter Identification Method Using Rotation Feature Decoupling for Secure 6G](https://ieeexplore.ieee.org/document/10419686)".
* If you find our project helpful for your research, please consider citing our work. Thank you!
```
@INPROCEEDINGS{10419686,
  author={Xu, Lai and Shi, Wenjuan and Fu, Xue and Xu, Hua and Wang, Yu and Adebisi, Bamidele and Gui, Guan},
  booktitle={2023 IEEE 23rd International Conference on Communication Technology (ICCT)}, 
  title={Few-Shot Specific Emitter Identification Method Using Rotation Feature Decoupling for Secure 6G}, 
  year={2023},
  volume={},
  number={},
  pages={490-494},
  keywords={Training;6G mobile communication;Wireless communication;Simulation;Feature extraction;Stability analysis;Task analysis;Specific emitter identification (SEI);few-shot learning;self-supervised learning;rotation prediction},
  doi={10.1109/ICCT59356.2023.10419686}}
```

* The "[main-experiment](./main-experiment)" folder is used for pretext task and downstream task.
* The "[ablation-experiment](./ablation-experiment)" folder is used for verifing the impact of mini-target in pretext task to downstream task.
* The [Enhanced Few-Shot Specific Emitter Identification via Phase Shift Prediction and Decoupling](https://ieeexplore.ieee.org/document/10614374/) and PSPD project is the continuation and improvement of this project.

# 📫 Contact
- Mail: [xulai@njupt.edu.cn](mailto:xulai@njupt.edu.cn)

# 🏗️ Framework
![Framework of FS-SEI Method Using RFD](./fig/framework.png)

# 💽 Datasets
* The dataset we used is from [https://genesys-lab.org/oracle](https://genesys-lab.org/oracle).
* We cut this 16-class Wi-Fi dataset into 2 different datasets. Specifically, we divide the first 10 classes as
an auxiliary dataset for pretext task, and the last 6 classes as a few-shot dataset for downstream task.
* Info of the dataset is displayed in the following table.

| Parameters | Value |
| :---: | :---: |
|Dataset | WiFi |
|Standard | [IEEE 802.11a](https://standards.ieee.org/ieee/802.11a/1165/) |
|Dimension | (2, 6000) |
|Format | I/Q |
|Center frequency | 2.45 GHz |
|Sample rate | 5 Mbps |
|Transmitter | 16 USRP X310 |
|Receiver | 1 USRP B210 |
|Distance between transmitters | 6 in feet |
|Distance between transmitter and receiver | 62 in feet |

# 🏆 Performance
<!-- * FS-SEI based on RFD  
![FS-SEI based on RFD](./fig/unfreezed_pretrained.png)  
* FS-SEI without pretrain  
![FS-SEI without pretrain](./fig/unfreezed_untrained.png)  
* Average Line Chart: FS-SEI based on RFD VS FS-SEI without pretrain  
![Average Line Chart: FS-SEI using RFD VS FS-SEI without pretrain](./fig/average_comparison.png)  
* Abaltion experiment  
![Abaltion experiment](./fig/comparation_of_ablation.png) -->
The performance of our method is demonstrated in `subsection B` and `subsection C` of `section IV` in our paper.




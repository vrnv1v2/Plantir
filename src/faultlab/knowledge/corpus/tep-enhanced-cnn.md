---
id: enhanced-cnn-tep
title: Enhanced CNN with Global Features for Fault Diagnosis of Complex Chemical Processes
authors: Qiugang Lu, Saif S. S. Al-Wahaibi
year: 2022
url: https://arxiv.org/abs/2210.01727
license: arXiv non-exclusive distribution license 1.0
kind: paper
plant: tep
content: abstract and short verbatim excerpts (no redistribution licence; full text not stored)
---

## Abstract

Convolutional neural network (CNN) models have been widely used for fault diagnosis of complex systems. However, traditional CNN models rely on small kernel filters to obtain local features from images. Thus, an excessively deep CNN is required to capture global features, which are critical for fault diagnosis of dynamical systems. In this work, we present an improved CNN that embeds global features (GF-CNN). Our method uses a multi-layer perceptron (MLP) for dimension reduction to directly extract global features and integrate them into the CNN. The advantage of this method is that both local and global patterns in images can be captured by a simple model architecture instead of establishing deep CNN models. The proposed method is applied to the fault diagnosis of the Tennessee Eastman process. Simulation results show that the GF-CNN can significantly improve the fault diagnosis performance compared to traditional CNN. The proposed method can also be applied to other areas such as computer vision and image processing.

## Excerpt: the TEP case study (Section 4)

The TEP simulates a complex chemical process consisting of five units: a two-phase reactor, a vapor/liquid extractor, a condenser, a compressor, and a stripper. The closed-loop operation data of TEP contains 52 variables, including 41 process measurements and 11 manipulated variables. Normal and different types of faults are programmed into the simulator to generate the corresponding dataset. In this work, we use the large-sample TEP data available from Harvard University Rieth et al. (2017).

The selected dataset contains 20 different types of faults. Similar to Wu and Zhao (2018), we drop XMV(5) (compressor recycle valve) and XMV(9) (stripper steam valve) from the data due to their constant values in some simulations.

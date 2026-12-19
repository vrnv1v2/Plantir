---
id: deep-ad-tep
title: Deep Anomaly Detection on Tennessee Eastman Process Data
authors: Fabian Hartung, Billy Joe Franks, Tobias Michels, Dennis Wagner, Philipp Liznerski, Steffen Reithermann, Sophie Fellenz, Fabian Jirasek, Maja Rudolph, Daniel Neider, Heike Leitte, Chen Song, Benjamin Kloepper, Stephan Mandt, Michael Bortz, Jakob Burger, Hans Hasse, Marius Kloft
year: 2023
url: https://arxiv.org/abs/2303.05904
license: arXiv non-exclusive distribution license 1.0
kind: paper
plant: tep
content: abstract and short verbatim excerpts (no redistribution licence; full text not stored)
---

## Abstract

This paper provides the first comprehensive evaluation and analysis of modern (deep-learning) unsupervised anomaly detection methods for chemical process data. We focus on the Tennessee Eastman process dataset, which has been a standard litmus test to benchmark anomaly detection methods for nearly three decades. Our extensive study will facilitate choosing appropriate anomaly detection methods in industrial applications.

## Excerpt: the TEP dataset (Sections 1 and 3.1)

Over the past three decades, the Tennessee Eastman process (TEP) has arisen as a litmus test for learning anomaly detection on chemical process data. Virtually any newly proposed method is benchmarked by default on the TEP dataset, originally recorded by Downs and Vogel [1993] using a model TEP simulator for data generation.

TEP was based on an existing plant and the processes running in it. The data itself is synthetic, i.e., a simulation of the plant. It consists of five main modules, each a two-stage reactor, a condenser, a vapor-liquid separator, a stripper, and a reboiler, as well as 11 pneumatic valves, two pumps, and a compressor [Manca, 2020]. The version of the TEP data used here is available online [TEP] and is referenced in Rieth et al. [2018]. In addition to error-free data on which the algorithms are to be trained, it contains 20 different types of erroneous data sets and their complete simulation. Of these 21 data sets, there are 500 other runs, each of which is initialized with a different random value. The time points in each sample are generated every three minutes for 25 hours for the training data and 48 hours for the test data with 53 parameters.

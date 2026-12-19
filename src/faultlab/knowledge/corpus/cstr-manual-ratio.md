---
id: manual-ratio
title: Feed ratio control
authors: FaultLab
year: 
url: 
license: written for this repository
kind: manual
plant: cstr
note: Fictional operating documentation for the simulated CSTR in plant/model.py.
---

The B feed valve holds the B-to-A ratio at 1.0. A step in the ratio setpoint, or
a miscalibrated ratio station, changes the B feed flow without any change in the
A feed. Excess B leaves less A unreacted, so reactor pressure falls rather than
rises, which separates a ratio fault from a loss of A feed.

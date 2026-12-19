---
id: manual-instruments
title: Instrument reliability notes
authors: FaultLab
year: 
url: 
license: written for this repository
kind: manual
plant: cstr
note: Fictional operating documentation for the simulated CSTR in plant/model.py.
---

Thermocouples in the reactor drift with age and can develop a bias of several
degrees. A biased reactor thermometer is dangerous precisely because the control
loop believes it: if the instrument reads high, the controller opens the cooling
water valve and drives the real reactor temperature down, while the display still
shows the setpoint.

The separator temperature is the independent cross-check. The separator normally
runs a fixed distance below the reactor. If the reactor reading moves away from
what the separator implies, suspect the instrument rather than the process. A
process fault moves both; an instrument fault moves only one.

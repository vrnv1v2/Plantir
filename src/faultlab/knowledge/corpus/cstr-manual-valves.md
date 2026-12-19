---
id: manual-valves
title: Control valve maintenance
authors: FaultLab
year: 
url: 
license: written for this repository
kind: manual
plant: cstr
note: Fictional operating documentation for the simulated CSTR in plant/model.py.
---

Control valves develop stiction as packing ages. A sticking valve does not
respond to small controller moves; the integral term winds up until the valve
breaks free and slips past its target, then the cycle repeats. The signature is a
sustained oscillation in the valve position and in the controlled variable, with
no net change in average valve position and no corresponding change in any
process input. Stiction is an actuator fault: the plant itself is healthy and
nothing upstream has changed.

---
id: paper-closed-loop
title: Notes on diagnosis under feedback control
authors: FaultLab
year: 
url: 
license: written for this repository
kind: paper
plant: cstr
note: A summary written for FaultLab, not a quotation from the publication.
---

Feedback control systematically hides faults. A well-tuned loop absorbs a
disturbance by moving its manipulated variable, so the controlled variable barely
changes and the fault appears in the actuator signal instead. Diagnosis in closed
loop therefore has to reason about the controller's effort as evidence, and must
distinguish faults in the process, in the sensor the loop depends on, and in the
actuator the loop commands. These three classes demand different responses and
can produce similar measurement patterns.

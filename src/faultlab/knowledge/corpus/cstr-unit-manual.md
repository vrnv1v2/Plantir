---
id: unit-manual
title: Reactor unit operating manual, section 2
authors: FaultLab
year: 
url: 
license: written for this repository
kind: manual
plant: cstr
note: Fictional operating documentation for the simulated CSTR in plant/model.py.
---

The unit is a cooled continuous stirred-tank reactor feeding a flash separator.

Two feeds enter the reactor: an A feed and a B feed, both at about 80 degC. The
reaction A + B -> C is exothermic. Heat is removed by cooling water through a
jacket; the cooling water supply arrives at about 25 degC from the site utility
system. Liquid leaves the reactor to a separator, which produces the product
stream. Vapour is purged to hold pressure, and the rest returns as recycle.

Four control loops hold the plant steady:
  - Reactor temperature at 94 degC, by moving the cooling water valve.
  - Reactor level at 65%, by moving the product valve.
  - Reactor pressure at 2700 kPa, by moving the purge valve.
  - B-to-A feed ratio at 1.0, by moving the B feed valve.

Because the loops act, a disturbance usually shows up first as a controller
working harder, and only then as the controlled variable moving. A valve sitting
far from its usual position is evidence about the cause, not a cause itself.

There is no feed temperature instrument. A change in feed enthalpy has to be
inferred from the energy balance around the reactor and jacket.

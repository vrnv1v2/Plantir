---
id: manual-feed
title: Feed system operating notes
authors: FaultLab
year: 
url: 
license: written for this repository
kind: manual
plant: cstr
note: Fictional operating documentation for the simulated CSTR in plant/model.py.
---

The A and B feeds are preheated against the product stream before entering the
reactor, nominally to 80 degC. There is no temperature instrument on the combined
feed line. A fall in product-side flow or a change in the upstream preheat duty
changes the feed enthalpy entering the reactor. The reactor temperature loop sees
this as extra heat and opens the cooling water valve, which looks very like
fouling from the valve position alone. The two are separated by the energy
balance: a feed enthalpy change leaves the exchanger's heat-transfer coefficient
at its clean value, whereas fouling reduces it.

Loss of A feed is usually abrupt, caused by a tripped pump or a closed isolation
valve. Unreacted A accumulates, reactor pressure rises, and the reactor level
falls because less liquid is entering. Product purity moves because the feed
ratio to the reaction has changed.

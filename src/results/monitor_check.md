## Alarm check: static vs dynamic PCA on TEP

Fitted on fault-free training runs 1-40 (first hour skipped); T2 and SPE limits at the 99th percentile of training runs 41-50. Alarm: 3 new samples in a row over either limit (3 + lags lagged rows; see `science/detect.py`). Delays are from the fault start at 8 h, in minutes; samples are 3 min apart.

| | static (lags=0) | dynamic (lags=2) |
|---|---|---|
| components (90% of variance) | 31 of 52 | 67 of 156 |
| false alarms before 8 h | 0 of 150 runs | 0 of 150 runs |

Testing runs with the same run number share their first 8 hours (checked: IDV 1 and IDV 2 run 1 are identical before 8 h), so the false-alarm row covers 10 distinct normal stretches, each counted once per fault.

| fault | static: detected, median delay | dynamic: detected, median delay | dynamic: most common top-3 readings |
|---|---|---|---|
| IDV 1 A/C feed ratio step | 100% of 10, 6 min | 100% of 10, 9 min | Stripper pressure (xmeas_16, 10/10), Component C in purge gas (stream 9) (xmeas_31, 10/10), Component A in reactor feed (stream 6) (xmeas_23, 10/10) |
| IDV 2 B composition step | 100% of 10, 24 min | 100% of 10, 30 min | Component B in purge gas (stream 9) (xmeas_30, 10/10), Purge rate (stream 9) (xmeas_10, 10/10), Purge valve (stream 9) (xmv_6, 10/10) |
| IDV 4 Reactor cooling water inlet temperature step | 100% of 10, 0 min | 100% of 10, 0 min | Reactor cooling water flow valve (xmv_10, 10/10), Reactor temperature (xmeas_9, 10/10), Reactor cooling water outlet temperature (xmeas_21, 9/10) |
| IDV 5 Condenser cooling water inlet temperature step | 100% of 10, 0 min | 100% of 10, 0 min | Product separator temperature (xmeas_11, 10/10), Condenser cooling water outlet temperature (xmeas_22, 10/10), A and C feed flow (stream 4) (xmeas_4, 10/10) |
| IDV 6 A feed loss | 100% of 10, 0 min | 100% of 10, 0 min | A feed flow valve (stream 1) (xmv_3, 10/10), A feed flow (stream 1) (xmeas_1, 10/10), Component A in purge gas (stream 9) (xmeas_29, 8/10) |
| IDV 7 C header pressure loss | 100% of 10, 0 min | 100% of 10, 0 min | A and C feed flow valve (stream 4) (xmv_4, 10/10), A and C feed flow (stream 4) (xmeas_4, 10/10), Reactor level (xmeas_8, 10/10) |
| IDV 8 A, B, C feed composition varies | 100% of 10, 56 min | 100% of 10, 63 min | Component C in purge gas (stream 9) (xmeas_31, 9/10), Stripper pressure (xmeas_16, 7/10), Component A in purge gas (stream 9) (xmeas_29, 5/10) |
| IDV 10 C feed temperature varies | 100% of 10, 122 min | 100% of 10, 122 min | Stripper temperature (xmeas_18, 10/10), Stripper steam flow (xmeas_19, 10/10), Component E in product (stream 11) (xmeas_38, 5/10) |
| IDV 11 Reactor cooling water inlet temperature varies | 100% of 10, 24 min | 100% of 10, 22 min | Reactor cooling water flow valve (xmv_10, 10/10), Reactor temperature (xmeas_9, 10/10), Reactor cooling water outlet temperature (xmeas_21, 10/10) |
| IDV 12 Condenser cooling water inlet temperature varies | 100% of 10, 15 min | 100% of 10, 17 min | Condenser cooling water outlet temperature (xmeas_22, 10/10), Product separator temperature (xmeas_11, 10/10), A and C feed flow (stream 4) (xmeas_4, 9/10) |
| IDV 13 Reaction kinetics drift | 100% of 10, 108 min | 100% of 10, 112 min | Stripper pressure (xmeas_16, 10/10), Reactor pressure (xmeas_7, 7/10), Product separator pressure (xmeas_13, 6/10) |
| IDV 14 Reactor cooling water valve sticking | 100% of 10, 0 min | 100% of 10, 0 min | Reactor cooling water outlet temperature (xmeas_21, 10/10), Reactor cooling water flow valve (xmv_10, 10/10), Reactor temperature (xmeas_9, 10/10) |

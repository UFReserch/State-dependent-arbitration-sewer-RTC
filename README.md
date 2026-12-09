# Urban Sewer Real-time Control

Implementation and aggregate figure data for *State-dependent arbitration of heterogeneous control knowledge for real-time flood mitigation in urban drainage systems*.

The H120 controller reconstructs hydraulic states, generates learned, hydraulic and rule-based candidates, and compares their predicted returns with HOLD. It retains 82 supervisory facilities: 57 pumps, 16 orifices and 9 weirs. Observations update every 300 s and control decisions every 600 s, using a 13-frame causal history.

## Code

| File | Function |
|---|---|
| `RTC/controller.py` | Assemble the frozen proposed controller |
| `RTC/run_rtc.py` | Run RTC with authorized external inputs |
| `RTC/rtc/state_estimator.py` | GRU–GNN hydraulic-state reconstruction |
| `RTC/rtc/action_effect_model.py` | First-action hydraulic-effect prediction |
| `RTC/rtc/learned_candidate_generation.py` | Learned action probes |
| `RTC/rtc/hydraulic_candidate_generation.py` | Hydraulic candidate generation |
| `RTC/rtc/rule_based_candidate.py` | Rule-informed candidate generation |
| `RTC/rtc/candidate_arbitration.py` | Candidate-return comparison and ACTION/HOLD selection |
| `RTC/rtc/engineering_constraints.py` | Engineering feasibility and empirical support |
| `RTC/rtc/simulation_loop.py` | Causal observations, control callbacks and SWMM execution |

`RTC/controller_config.json` records the publication settings. The controller loads the original frozen assets from an external private manifest; no training or model resizing is performed.

## Figures

`figure_index.csv` lists the manuscript figure numbers and their plotting scripts. Public data support Fig.3–5, Fig.6(b), Fig.7 and Fig.S1. Fig.6 contains only three system-wide balance totals. Fig.S2 is code-only and requires externally held local hydraulic data. Fig.1–2 are omitted.

Fig.S1 uses 40 action-effect pairs and 90 candidate-return pairs, with candidate-weighted errors. The two protocols are distinct, and these plots do not establish out-of-distribution calibration. TFV totals use cumulative SWMM statistics rather than integration of sampled flood rates. PFOO is a finite-budget best-found reference.

## Run

Install `requirements.txt`; Arial is required for plotting. Figure outputs must be written outside this repository.

```powershell
python run_figures.py --output ../figure_outputs
python -m unittest discover -s tests -v
python verify_release.py
```

RTC requires an authorized private asset manifest and SWMM inputs. All inputs, model assets and simulation outputs must stay outside this repository.

```powershell
python RTC/run_rtc.py --private-manifest /private/assets.json --source-inp /private/source.inp --runtime-inp /private/runtime.inp --output /private/new_run --device cpu
```

## Data restrictions

The authors have no permission to redistribute the utility network. Network models, topology, coordinates, physical attributes, facility/sensor mappings, actual utility identifiers, model checkpoints, network-wide node arrays and local hydraulic records are excluded. The released tables contain only the aggregate results needed by the public plots. Full case-study reproduction requires separate data-owner authorization; access to restricted data is not promised.

## AI assistance

OpenAI Codex assisted with code organization, plotting adapters, validation and documentation. Experimental values were read from existing simulations; no synthetic results, generative scientific images or model retraining were used for this release. This disclosure covers release preparation, not unverified historical writing practices.

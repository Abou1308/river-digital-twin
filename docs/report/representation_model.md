# Representation Model

<!-- Replaces the "Representation Model" section of course/main.md.
     Figure: docs/report/representation_model.pdf (regenerate with make_representation_diagram.py). -->

#### Overview.

No sensor in the dataset measures heavy metals, quality classes or reuse
options, so the twin cannot simply mirror its inputs. Its representation
is a chain of abstraction levels
(Figure [2](#fig:representation){reference-type="ref"
reference="fig:representation"}): raw sensor and lab messages are turned
into derived features, these drive a hidden metal state estimated by the
soft sensor, the metal state is translated into the regulatory terms the
users work with, and those in turn drive the outputs (sampling advice and
alerts). Each level only reads from the level before it, so every number
on the dashboard can be traced back to the readings it came from.

<figure id="fig:representation" data-latex-placement="htbp">
<img src="representation_model.pdf" style="width:100%" />
<figcaption>Representation model per modelled station. Columns are
abstraction levels; solid arrows mean "is derived from / updates", the
dashed arrow means "is checked against" (a lab result is compared with
the prediction made without it, before it is used).</figcaption>
</figure>

#### Entities and Variables.

::: {#tab:entities}
| Entity | Level | Variables | Updated when |
|:--|:--|:--|:--|
| River, Station | static | river, coordinates, role (modelled / downstream), its sensors | never (configuration) |
| Reach | static | upstream and downstream station | never; used for validation only (see below) |
| Sensor stream | raw | latest value, timestamp, censored flag | every reading (10 min--1 day) |
| Lab sample | raw | Cd, Cu, Ni, Pb, Zn, lutum, organic carbon | when the result arrives (14 days after sampling) |
| Sensor health | derived | ok / silent / stuck / invalid, since when | every reading, and on a clock check |
| Input windows | derived | discharge and turbidity mean over 24 h and 7 d, SPM over 7 d, season | every reading |
| Sediment properties | derived | lutum, organic matter (median of the last 5 lab results) | every lab result |
| Metal state | hidden | mean vector and covariance of ln concentration (5 metals); Kalman level $a_t$ | every 6 simulated hours (predict); every lab result (update) |
| Lab vs prediction | hidden | error, inside 90% interval or not, CUSUM statistic per metal | every lab result |
| Quality state | regulatory | probability of each of 4 water-bed classes, 5 land classes and 9 reuse applications; the metal most likely to cause a failure | after every metal-state update |
| Sampling advice | output | sample now or not, and why | after every quality update |
| Alert | output | time, station, kind (class change, drift, sensor problem), message, severity | on a state transition (below) |

: Entities of the representation model, per modelled station.
:::

#### Relationships.

A river has stations, and a station owns its sensors and lab samples.
Sensor readings feed the input windows, which together with the lab
history drive the metal state. The metal state and the sediment
properties together determine the quality state, because Dutch class
limits for metals depend on the lutum and organic-matter content of the
sediment [@rbk2022]. Lab results play two roles: they are first compared
with the prediction made without them (validation and drift detection),
and only then used to update the metal state and the sediment
properties. Alerts are raised by three entities: the quality state (the
most likely water-bed class changes with probability $\ge 0.6$), the lab
comparison (the CUSUM statistic crosses its threshold), and sensor health
(a sensor goes silent, gets stuck or sends impossible values).

#### Higher-Level Abstractions.

The twin goes beyond raw measurements in four steps. (1) The *metal
state* is an estimate of something no sensor observes. (2) Because it is
a joint distribution rather than five numbers, it carries uncertainty
and the correlation between metals, which matters because the worst
metal decides the class. (3) The *quality state* re-expresses that
distribution in the users' own vocabulary: the probability that dredged
sediment would fall in each legal class or be fit for each reuse
application [@bal]. (4) *Sampling advice* and *alerts* turn the state
into actions. Probabilities, not single labels, are kept on purpose: a
sample estimated at 55% "class A" and one at 99% "class A" call for
different actions, and a hard label would hide that difference.

#### Choice and Justification.

We kept a representation per station rather than a network model
because the extra structure was tested and did not pay off.

- **Propagating estimates along the river.** The configuration defines
  reaches from Lobith to Kampen (IJssel, ~125 km) and from Eijsden to
  Keizersveer (~230 km); both downstream stations have only about four
  lab samples a year and no sensors. We tested whether the upstream
  estimate, shifted by 0 to 30 days and corrected with a fixed offset
  learned on 2015--2017, predicts the downstream lab results of
  2018--2020 (`analysis/09_downstream_transfer.py`). It was not
  significantly better than the long-term downstream average at either
  station, and at Keizersveer lags of 7 and 14 days were significantly
  worse. A flux or travel-time model on reaches would therefore add
  complexity without evidence that it improves the state, so reaches are
  kept only as structure and for future validation.
- **Hydrological regime as a state variable.** We tested adding whether
  the river is rising, the days since the last flood and a combined river
  state as inputs (`analysis/08_river_state.py`). On the 2018--2020
  validation years none lowered the error (mean median error 15.8%
  without, 15.7--16.9% with), so the regime is not part of the state.
- **Raw readings as the state.** Not possible: no sensor measures metals
  or classes.
- **Five independent metals.** Ignores that metals rise and fall together
  and that the worst one decides the class; the joint state handles both.
- **A single class label.** Hides how close the sediment is to a limit
  (see above).
- **A physical transport model.** Needs bed exchange and travel-time data
  that the dataset does not contain.

Sensor health was added to the state because a twin that silently
estimates from a dead sensor misrepresents its own reliability. Over
2021--2024 it raised 32 warnings, each a real event, for example 105
days without turbidity at Eijsden from May 2021
(`analysis/12_sensor_health.py`).

#### Assumptions and Parameters.

The soft sensor's noise variances, regression weights and error
distribution are fitted per station on 2012--2020 data, while class
limits and soil-type corrections follow Dutch regulations. Our main
assumptions are the 14-day lab turnaround, estimating current lutum and
organic matter as the median of the last five lab samples, and
converting organic carbon to organic matter using a factor of $1.97$, as
measured for Dutch freshwater sediments [@vandenberg1998]. Sensor-health
limits (silent after 6 h for discharge, 12 h for turbidity, 3 days for
daily SPM; stuck after 12 h on one value) were set from the gaps and
repeats seen in the sensor data.

#### State Synchronisation.

Incoming sensor readings continuously update the input windows and the
sensor health, and every six simulated hours the soft sensor generates a
new estimate from the current windows and all lab results received so
far. Each arriving lab result is first evaluated against the prediction
made for its sample time without it, and then assimilated into the
filter. At startup, the filter loads its training fit and populates the
input windows and sediment properties from data available up to that
point.

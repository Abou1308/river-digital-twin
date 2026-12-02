# Dredging thresholds for metals in the Netherlands

Literature review behind `rdt.quality` and the dashboard's *Dredging use cases* panel. It covers which
legal limits decide what dredged sediment may be used for, and how the twin turns its metal estimates
into those classes. Every value was read from the official consolidated legal texts on 2026-11-30.

## 1. Legal framework (since 1 January 2024)

Under the Environment and Planning Act (Omgevingswet), the reuse of soil and dredged material is governed
by two texts.

| Text | Role | Version used |
|---|---|---|
| **Environmental Activities Decree (Bal)**, section 4.120 "applying soil or dredged material" (art. 4.1269–4.1279) and annex IIa | What may be applied or spread where, and which class requirement applies | BWBR0041330, in force from 2026-11-20 |
| **Soil Quality Regulation 2022 (Rbk)**, annex B (tables 1, 2, 3a–3e) and annex G (soil-type correction) | The numbers: class limits and use-case limits, in mg/kg dry matter | BWBR0047808, in force from 2026-01-31 |

The previous Soil Quality Decree and the Soil Quality Regulation 2007 were replaced, but the *values* for
metals carried over largely unchanged. The class names changed, though: "class A / B" is now "slightly /
moderately contaminated", and "not contaminated" (the AW2000 background value) is now "clean" (freely
usable) for water beds.

## 2. Quality classes

**Water-bed classes**, Rbk annex B table 2, upper limit of each class, standard soil (mg/kg dry matter):

| Metal | clean | slightly contaminated | moderately contaminated | heavily contaminated |
|---|---|---|---|---|
| Cd | ≤ 0.60 | ≤ 4 | ≤ 14 | > 14 |
| Cu | ≤ 40 | ≤ 96 | ≤ 190 | > 190 |
| Ni | ≤ 35 | ≤ 50 | ≤ 210 | > 210 |
| Pb | ≤ 50 | ≤ 138 | ≤ 580 | > 580 |
| Zn | ≤ 140 | ≤ 563 | ≤ 2000 | > 2000 |
| As | ≤ 20 | ≤ 29 | ≤ 85 | > 85 |
| Cr | ≤ 55 | ≤ 120 | ≤ 380 | > 380 |
| Hg | ≤ 0.15 | ≤ 1.2 | ≤ 10 | > 10 |

**Land classes**, Rbk annex B table 1, standard soil. The "heavily contaminated" boundary equals the
**soil intervention value** of Bal annex IIa.

| Metal | agriculture/nature | residential | industrial | moderately contaminated | heavily contaminated |
|---|---|---|---|---|---|
| Cd | ≤ 0.60 | ≤ 1.2 | ≤ 4.3 | ≤ 13 | > 13 |
| Cu | ≤ 40 | ≤ 54 | ≤ 190 | – | > 190 |
| Ni | ≤ 35 | ≤ 39 | ≤ 100 | – | > 100 |
| Pb | ≤ 50 | ≤ 210 | ≤ 530 | – | > 530 |
| Zn | ≤ 140 | ≤ 200 | ≤ 720 | – | > 720 |
| As | ≤ 20 | ≤ 27 | ≤ 76 | – | > 76 |
| Cr | ≤ 55 | ≤ 62 | ≤ 180 | – | > 180 |
| Hg | ≤ 0.15 | ≤ 0.83 | ≤ 4.8 | ≤ 36 | > 36 |

A "–" means the industrial limit already equals the intervention value, so for that metal there is no
separate "moderately contaminated" band. **The worst metal decides the class.** For metals in tables 1
and 2 there is no tolerance rule (no "may exceed by a factor" allowance).

## 3. Use cases and their requirements

| Use case (dashboard label) | Legal basis | Metal requirement used (standard soil unless noted) |
|---|---|---|
| Spread in fresh surface water | Bal art. 4.1269(3b), 4.1278; Rbk table 3c, column 3 | Cd 4, Cu 96, Ni 50, Pb 138, Zn 563 (= slightly contaminated limits). Column 2 has no metal values. |
| Spread in salt surface water | Bal art. 4.1278; Rbk table 3c, columns 4 and 5 | Column 4 on **measured** concentrations, with no soil correction (annex G, II): Cd 4, Cu 60, Ni 45, Pb 110, Zn 365. Up to two *non-priority* substances (Water Framework Directive; printed in italics: Cu, Zn, As, Cr) may be up to **1.5×** column 4. Nothing may exceed column 5 (= moderately contaminated limits). |
| Spread on adjacent land (≤ 10 km) | Bal art. 4.1269(3a), 4.1278; Rbk table 3b, column 2 | Cd 2.7, Cu 190, Ni 58, Pb 183, Zn 720 (strict, no tolerance). Applies only to dredged material from regional waters. |
| Apply in surface water | Bal art. 4.1272(2) | At most **moderately contaminated** (table 2), and no worse than the receiving water bed |
| Apply on land: agriculture/nature, residential, industrial | Bal art. 4.1272(1), the *double test* | At most the land-use class of the site (table 1, column 2/3/4), and no worse than the quality class of the receiving soil |
| Large-scale application on land / in water | Large-scale application (≥ 5000 m³, minimum layer thickness, cover layer): Bal art. 4.1274(2); Rbk table 3a, column 2 | Emission test values Cd 4.3, Cu 113, Ni 100, Pb 308, Zn 430, **and** at most industrial (land) or moderately contaminated (water) |
| Not reusable | Above the intervention value: *heavily contaminated* | Treatment or landfill. Bal art. 4.1273 allows it only for diffuse contamination at a site that is itself heavily contaminated. |

Not modelled: filling deep pits (Bal art. 4.1276, Rbk tables 3d/3e), site-specific rules set by the
authority (Bal art. 4.1273/4.1279), and a municipality's local soil-quality map or soil management
policy, which can set area-specific limits.

## 4. Soil-type correction (Rbk annex G)

The limits hold for a *standard soil* with 25% clay (particles < 2 µm) and 10% organic matter (OM).
Every measurement is converted to standard soil before it is compared with a limit:

```
G_standard = G_measured × (A + 25·B + 10·C) / (A + B·clay% + C·OM%)
```

with clay and OM at least 2% and no maximum, for inorganic substances (annex G, table 3).

| | A | B | C |
|---|---|---|---|
| Cd | 0.4 | 0.007 | 0.021 |
| Cu | 15 | 0.6 | 0.6 |
| Ni | 10 | 1 | 0 |
| Pb | 50 | 1 | 1 |
| Zn | 50 | 3 | 1.5 |

The one exception is Rbk table 3c, column 4 (spreading in salt water), which is tested on measured
concentrations. Suspended sediment in the Rhine and Meuse is rich in clay and organic matter (median clay
about 32–37%, organic carbon about 5–8%), so the correction *lowers* the values by about 15–25%. That
matters near class boundaries.

**Organic carbon → organic matter.** The regulation requires organic matter measured as loss on ignition
(NEN 5754). The Rijkswaterstaat data report organic carbon. There is no official conversion factor:

- the classic van Bemmelen factor of 1.724 assumes 58% carbon in organic matter;
- reviews find 1.9–2.0 a better average, e.g. Pribyl (2010), *Geoderma* 156, 75–83, and Ranney (1969), *SSSA Proc.* 33, 809–811;
- for Dutch freshwater sediments specifically, Van den Berg (H2O, 1998, a study for STOWA) measured 1.97
  (literature range 1.8–2.4).

The config default is `quality.corg_to_om: 1.97`, the only value measured on sediments like ours. Using
1.724 gives lower OM, so slightly higher standard-soil values and a slightly worse class. Between 1.97 and
2.0 the difference is small: on 2021–2024 the live water-bed class Brier score is 0.514 vs 0.521 at
Eijsden and 0.515 for both at Lobith (`rdt run --no-dashboard`). The factor also changes the observed
classes, so it is chosen on the source, not on the score.

## 5. How the twin uses this

1. Every estimate (every 6 h simulated time) is a joint distribution over Cd, Cu, Ni, Pb and Zn in log space. Its spread is
   the spread of a **lab result** (level uncertainty, drift since the last result, and sample-to-sample noise).
   Its shape is heavier-tailed than a normal (a Student-t, tail weight fitted per station on 2012–2020): past lab
   results missed the prediction by a lot about 4 times as often as a normal allows, which made probabilities near
   0% / 100% overconfident (`analysis/06_interval_shape_check.py`). The 90% range is the same as with a normal.
2. `QualityAssessor` draws 4000 joint samples from it.
3. Each sample is converted to standard soil with the median clay and organic carbon of the station's last 5
   lab results, as known at that time. Results from before the replay that the lab had already reported are preloaded.
4. Each sample is classified, with the worst metal deciding, and each use case is tested.
5. The share of draws gives the probability: *if a sample of this suspended sediment were analysed now, how
   likely would it meet the requirement?*

Joint draws keep the correlation between metals, so "all metals pass" is not computed as a product of
independent probabilities. The dashboard shows:

- the current class probabilities;
- a chart over time of the class probabilities or of one use case;
- a table with the probability per use case, a verdict (likely ≥ 90%, unlikely ≤ 10%) and the metal most likely to block it.

The twin raises a `class_change` alert when the most likely water-bed class changes, with at least 60% probability
(`quality.alert_min_prob`).

## 6. Limitations

- **Only five metals.** A real classification also covers As, Cr, Hg, PAHs, PCBs, mineral oil, organochlorine
  pesticides and, depending on the use, asbestos. Large-scale application also needs a leaching test (table 3a,
  column 3), and spreading on land a toxic-pressure test (ms-PAF, table 3b, column 3). A "likely" here is
  **necessary, not sufficient**.
- **Suspended matter, not a dredged batch.** The twin estimates the quality of suspended sediment at the
  monitoring station, which is a proxy for freshly deposited sediment downstream. A real batch is a mix of
  layers deposited over years, sampled and averaged per NEN 5720 or the BRL certification protocol. A dredged
  volume is judged on the mean of several samples, so it is less variable than the single-sample
  probabilities shown.
- **The receiving soil or water bed is unknown.** The "no worse than the receiving soil" half of the double
  test, and site-specific rules or local soil-quality maps, are not included.
- **Organic matter** comes from organic carbon through an assumed factor (§4).
- Values are as of the versions above. Check the current texts before using them for anything formal.

## Sources

- Soil Quality Regulation 2022 (Rbk), annexes B and G, official XML:
  https://repository.officiele-overheidspublicaties.nl/bwb/BWBR0047808/2026-01-31_0/xml/BWBR0047808_2026-01-31_0.xml
  (readable at https://wetten.overheid.nl/BWBR0047808/)
- Environmental Activities Decree (Bal), section 4.120 and annex IIa:
  https://repository.officiele-overheidspublicaties.nl/bwb/BWBR0041330/2026-11-20_0/xml/BWBR0041330_2026-11-20_0.xml
- Explanations by IPLO, the government's information point on the environment act (pages in Dutch):
  - soil standards and quality requirements: https://iplo.nl/thema/bodem/regelgeving/hergebruik-bouwstoffen-grond-baggerspecie/kwaliteitseisen-toepassen-grond-baggerspecie/normen-kwaliteitseisen-bodem/
  - spreading dredged material: https://iplo.nl/thema/bodem/regelgeving/hergebruik-bouwstoffen-grond-baggerspecie/kwaliteitseisen-toepassen-grond-baggerspecie/kwaliteitseisen-verspreiden-baggerspecie/
  - applying in surface water: https://iplo.nl/thema/bodem/regelgeving/hergebruik-bouwstoffen-grond-of-baggerspecie/kwaliteitseisen-toepassen-grond-baggerspecie/kwaliteitseisen-toepassen-oppervlaktewater/
- Intervention values and soil-type correction (background: Soil Remediation Circular 2009, annex 1):
  https://omgevingsweb.nl/wetgeving/circulaire-bodemsanering-2009/bijlage-1-streefwaarden-grondwater-interventiewaarden-bodemsanering-indicatieve-niveaus-voor-ernstige-verontreiniging-bodemtypecorrectie-en-meetvoorschriften/
- Organic carbon to organic matter:
  - Van den Berg (1998), in *H2O*, study for STOWA: organic matter / organic carbon of 1.97 for Dutch
    freshwater sediments (full reference to be added).
  - Pribyl, D.W. (2010). A critical review of the conventional SOC to SOM conversion factor. *Geoderma* 156, 75–83.
  - Ranney, R.W. (1969). An organic carbon–organic matter conversion equation for Pennsylvania surface soils.
    *Soil Sci. Soc. Am. Proc.* 33, 809–811: https://www.nue.okstate.edu/Index_Publications/OC-OM%20for%20pennsylvania%20surface%20soils.pdf
  - University of Waikato research commons, on OC/OM ratios: https://researchcommons.waikato.ac.nz/bitstreams/6b5c2c39-5739-4142-b44e-698f9c34000d/download

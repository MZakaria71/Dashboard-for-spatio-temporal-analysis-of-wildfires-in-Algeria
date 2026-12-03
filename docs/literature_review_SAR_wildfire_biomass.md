# SAR for Wildfire Suppression Mapping and Biomass Evaluation: A Literature Review in the Context of Northern Algeria

*Prepared for the ESA fellowship project built around the Algeria Wildfire Analysis dashboard (CRAT). Draft of 3 December 2026.*

---

## 1. Scope and framing

The dashboard in this repository currently describes the Algerian fire regime from three passive or thermal sources: MODIS MCD64A1 burned area (500 m, monthly), MCD12Q1 land cover, and FIRMS MODIS/VIIRS active fire detections, plus a reanalysis fire-weather layer, aggregated to wilaya (ADM1) and commune (ADM2) level for 2001-2026. The fellowship's stated direction is to bring Synthetic Aperture Radar (SAR) into this system for two purposes:

1. **Suppression mapping**: mapping that supports fire suppression and its planning, before, during and immediately after an event. In this review the term covers (a) near-real-time (NRT) mapping of fire perimeters and progression when smoke and cloud blind optical sensors, (b) fuel state and fuel structure mapping that informs pre-positioning and fuel-break planning, and (c) rapid post-event burned area and severity mapping that feeds damage assessment and the next season's planning.
2. **Biomass evaluation**: estimating the above-ground biomass (AGB) at risk before a fire, the biomass consumed (and hence emissions) by a fire, and the post-fire recovery of biomass.

The review is organised around the physics that links SAR to these tasks (Section 2), the literature on each task (Sections 3-6), what has and has not been done in Algeria and the Maghreb (Section 7), the missions and datasets available in 2026 (Section 8), and the research gaps that a fellowship can credibly address (Section 9), with a concrete pathway that builds on the existing code (Section 10).

---

## 2. Why SAR, and why it matters in northern Algeria

**The operational argument.** SAR images through cloud and smoke, day and night. Ban et al. (2020) make this the central motivation for SAR-based progression monitoring, noting that before their work no study had used SAR for wildfire progression monitoring. During large Algerian events (Tizi Ouzou and Béjaïa in August 2021, Béjaïa and Bouira in July 2023), dense smoke plumes cover the very areas where perimeters are most needed, so optical burned-area mapping (Sentinel-2, Landsat) is often delayed until the plume clears.

**The resolution argument.** MCD64A1 at 500 m misses or underestimates small and fragmented fires, which are typical of the mosaic of maquis, cropland and forest in the Tell Atlas. Sentinel-1 at about 10-20 m (GRD) can resolve these, and the global comparison by Belenguer-Plomer et al. (2019) found a Sentinel-1 algorithm improved the mean Dice coefficient by 0.13 relative to MCD64A1 v6 across 18 validation sites.

**The structural argument.** Optical indices (dNBR, RdNBR, RBR) respond mainly to canopy colour and char. SAR responds to the geometry and water content of vegetation elements (leaves, branches, trunks) and of the soil beneath. It therefore carries information on vegetation structure and, at longer wavelengths, on woody biomass, which optical sensors cannot measure directly. This is the basis of the biomass component of the project.

**The complications specific to the region.**

- *Terrain.* Most Algerian forest fires occur on steep slopes of the Tell Atlas (Kabylie, Babors, Edough, El Tarf, Tlemcen, Aurès). Kouachi et al. (2024) note that the mountainous terrain of the 2021 fires complicated even Landsat burned-area mapping. For SAR, slope controls the local incidence angle, causing foreshortening, layover and shadow. Tanase et al. (2010a) showed that burn severity estimation in Mediterranean pine forests improves markedly once local incidence angle is accounted for. Radiometric terrain flattening (gamma-nought normalisation; Small, 2011) and combining ascending and descending orbits are prerequisites, not refinements.
- *Low biomass.* Aleppo pine (*Pinus halepensis*), cork oak (*Quercus suber*), holm oak and maquis stands mostly carry low to moderate AGB. This is favourable for SAR biomass retrieval (below saturation) but makes the soil contribution relatively large.
- *Soil moisture.* The fire season (July-September) is dry, which is favourable: backscatter change after a fire is then mostly due to the loss of vegetation. The first autumn rains raise soil backscatter and can mask or mimic the burn signal. Belenguer-Plomer et al. (2019) list soil moisture, topography and the availability of dual-pass data among the main drivers of accuracy.

---

## 3. The SAR signal of burned vegetation

The response of backscatter to fire depends on wavelength, polarisation and the post-fire moisture condition. The consistent findings across the literature are:

| Band (wavelength) | Co-polarised (VV, HH) after fire | Cross-polarised (VH, HV) after fire | Key reference |
|---|---|---|---|
| X (~3 cm) | Increases with severity (more soil and trunk exposure, dry conditions) | Decreases | Tanase et al. (2010a), Mediterranean pine, Spain |
| C (~5.6 cm, Sentinel-1) | Increases or is weakly affected; strongly dependent on soil moisture | Decreases, the most robust single burn indicator at C-band | Tanase et al. (2010a); Imperatore et al. (2017), Sardinia |
| L (~23 cm, ALOS-2, NISAR) | Decreases with severity (loss of branch and trunk volume scattering) | Decreases, largest dynamic range | Tanase et al. (2010a, 2011) |
| P (~70 cm, BIOMASS) | Sensitive to trunk and large-branch biomass; little response to foliage loss | Same | Le Toan et al. (2011); Quegan et al. (2019) |

Three points from this body of work matter most for the project:

1. **Cross-polarisation is the most reliable burn indicator at every band.** Imperatore et al. (2017) reported a notable VH decline over fire-disturbed Sardinian forests with Sentinel-1, while co-polarised behaviour was less consistent, matching earlier C-band results in boreal and Mediterranean settings that showed co-polarised *increases* (Kasischke et al., 1994; Tanase et al., 2010a).
2. **L-band has the largest dynamic range.** In Mediterranean pine stands, ALOS PALSAR L-band backscatter changed by about 8 dB between unburned and recently burned forest (Tanase et al., 2011), much more than C-band. This is why NISAR and ROSE-L are important for the biomass component.
3. **Interferometric coherence carries independent information.** Burned areas lose volume decorrelation sources, so coherence over burned forest often rises relative to unburned forest, while coherence over burned grass and shrubland behaves differently. Tanase et al. (2010b) characterised X-, C- and L-band repeat-pass coherence over burned Mediterranean pine forests, and coherence-based mapping was later made operational (Section 4.2).

---

## 4. Burned area and fire progression mapping (the "suppression" axis)

### 4.1 Backscatter change detection

The classical approach compares pre- and post-fire backscatter through a difference or log-ratio and thresholds the result. Early work with ERS-1 in Alaska (Kasischke et al., 1994) and RADARSAT-1 in southern Europe (Gimeno & San-Miguel-Ayanz, 2004) established feasibility but also the sensitivity to moisture and terrain.

The **Radar Burn Ratio** (RBR; Tanase, Kennedy & Aponte, 2015a) formalised the log-ratio of post- to pre-fire backscatter as a severity index, analogous to optical dNBR. A companion comparison of optical and radar severity indices (Tanase, Kennedy & Aponte, 2015b) found optical indices were generally more accurate but radar indices were comparable in **low-biomass forests**, and that combining both reduced misclassification of unburned forest by 9% (eucalypt) and 3% (conifer). The low-biomass result is directly relevant to Algerian stands.

For Sentinel-1 at scale, Belenguer-Plomer et al. (2019) detected anomalous backscatter change with the Reed-Xiaoli detector, attributed it to fire using MODIS and VIIRS hotspots, and fell back to a random forest classifier where hotspots were absent. Validated over 21 Mha in 18 sites, the mean Dice coefficient was 0.59 ± 0.06, with best performance over forests and worst over grasslands. **This design (SAR change + FIRMS hotspots) maps almost one-to-one onto the dashboard's existing FIRMS ignition layer.**

At regional scale, Lohberger et al. (2018) mapped about 4.6 Mha burned across Indonesia in 2015 from Sentinel-1A (84% overall accuracy) and intersected it with land cover and peat maps to estimate 0.89 Gt CO₂e emitted, an early demonstration of the chain SAR burned area → biomass consumed → emissions.

### 4.2 Coherence-based mapping in emergency services

Donezar et al. (2019) evaluated the Sentinel-1 multitemporal coherence (MTC) composite (two amplitudes in red and green, coherence in blue) for burned area delineation in a mountainous Mediterranean area after the 2016 fires, within the Copernicus Emergency Management Service (CEMS) validation module. They reported high agreement with optical delineations and better accuracy at lower incidence angles. MTC is therefore already part of the toolkit used for rapid mapping activations, which matters because CEMS Rapid Mapping can be activated for Algeria through an authorised user. More recently, coherence combined with gradient boosting gave overall accuracy above 0.92 on both orbit directions for the 2017 Las Máquinas megafire in Mediterranean Chile, an ecosystem analogous to the Maghreb (Remote Sensing 18(18):3105).

### 4.3 Deep learning and SAR-optical fusion

- **NRT progression.** Ban et al. (2020) trained a CNN on Sentinel-1 time series to detect burned area in every new acquisition during a fire, outperforming the log-ratio operator on large Canadian and Californian fires. Zhang, Ban & Nascetti (2021) extended this with a residual U-Net trained on SAR inputs with pseudo-labels accumulated from Sentinel-2, using a "learning without forgetting" scheme so the model improves as a season progresses.
- **Fusion for wall-to-wall coverage.** Belenguer-Plomer et al. (2021) fused Sentinel-1 and Sentinel-2 in CNNs, matching or slightly exceeding single-sensor accuracy (DC 0.57 for Sentinel-1, 0.70 for Sentinel-2) while filling cloud gaps. Rashkovetsky et al. (2021) showed that multisensor deep segmentation (Sentinel-1, Sentinel-2, Sentinel-3, MODIS) yields robust fire maps when any single sensor fails.
- **Band comparison.** A 2024 study over the 2017-2019 Canadian fires found deep networks substantially improved SAR burned-area mapping and that **C-band depends more on pre-event data than L-band** (Remote Sensing 16(3):556). Unsupervised, saliency-guided CNNs have been proposed to reduce the dependence on labelled data (Remote Sensing 15(5):1184), a relevant option where Algerian reference perimeters are scarce.

### 4.4 Operational products

ESA's Fire CCI produced a Sentinel-1 burned area demonstrator (FireCCIS1SA10, tropical South America, 2017, ~40 m) and a SAR-optical algorithm tested in Africa. These remain demonstrators; the operational global products (MCD64A1, FireCCI51) are still optical or thermal. A historical review of burned area mapping from satellite EO is given by Chuvieco et al. (2019).

### 4.5 Fuel state and structure for pre-suppression planning

Suppression planning depends on where fuels are dry and continuous. Rao et al. (2020) estimated live fuel moisture content (LFMC) every 15 days at 250 m over the western United States with a physics-assisted recurrent network combining Sentinel-1 and Landsat-8, with best agreement in shrublands. However, a Mediterranean study found that adding Sentinel-1 did **not** improve LFMC estimates and that SAR alone increased errors (Forests 13(11):1846). LFMC from SAR in the Maghreb is therefore an open question rather than a ready tool. Fuel structure (canopy cover, height, continuity) is more mature: SAR backscatter and coherence combined with spaceborne lidar (GEDI, ICESat-2) are used to map canopy height and cover, which feed fuel-type classification.

### 4.6 What SAR cannot do for suppression

SAR does not detect flames or heat; active-fire detection remains thermal (FIRMS). SAR revisit is the binding constraint: one Sentinel-1 satellite gives a 12-day repeat on the same orbit, and Algeria was in this situation from the failure of Sentinel-1B (December 2021) until Sentinel-1C entered service, including during the 2023 fires. With Sentinel-1C and Sentinel-1D (launched 4 November 2025) flying 180° apart, the 6-day repeat is restored, and mixing ascending and descending passes gives a new view of a given fire every 2-3 days in the Mediterranean. That is useful for daily-to-multiday progression on long-duration events, not for hour-by-hour tactical decisions.

---

## 5. Burn severity

Severity links the suppression axis to the biomass axis, because severity is a proxy for combustion completeness. Findings relevant to Algeria:

- Cross-polarised C- and L-band backscatter, corrected for local incidence angle, gave the best severity estimates in Spanish Mediterranean pine forests (Tanase et al., 2010a).
- Severity estimation is most reliable at canopy level and degrades where surface fires leave the canopy intact (Tanase et al., 2015a).
- Optical-radar synergy reduces error (Tanase et al., 2015b).
- In Algeria, severity has so far been mapped only with optical data: Sentinel-2 and PlanetScope with SVM and CNN classifiers over Akfadou (Zikiou et al., 2024), Sentinel-2 burn ratios in Khenchela after the July 2021 fires (Boulghobra et al., 2021), and dNBR studies in El Tarf and Beni Salah. None of these used SAR, and none were validated with field Composite Burn Index (CBI) plots in a way that could calibrate a radar index.

---

## 6. Biomass evaluation

### 6.1 Pre-fire biomass (fuel load at risk)

**Physical basis and saturation.** Backscatter rises with AGB and saturates at a level that increases with wavelength. A study combining multi-temporal Sentinel-1 and polarimetric PALSAR-2 reported saturation near 50 Mg/ha at C-band and near 150 Mg/ha at L-band (Remote Sensing 10(9):1424). Above saturation, L-band backscatter can even decrease with biomass in dense forests (Mermoz et al., 2015). For Algerian forests, most of which are below 150 Mg/ha, L-band is well suited and C-band adds information in the lower range.

**Semi-arid and savanna analogues.** Mitchard et al. (2009) found a consistent L-band backscatter-AGB relationship across four African landscapes. Bouvet et al. (2018) produced the first 25 m AGB map of African savannahs and woodlands (0-85 Mg/ha) from the 2010 PALSAR mosaic, stratifying by wet and dry season to manage moisture effects. This method is the closest existing template for the open woodlands and maquis of the Maghreb, although the Bouvet map itself covers sub-Saharan Africa.

**Mediterranean evidence.** In Spanish Mediterranean pine forests, Random Forest models combining ALOS-2, Sentinel-1, Landsat-8 and airborne lidar mapped AGB change, but underestimated AGB above 100 Mg/ha and overestimated it at 30-45 Mg/ha (Velasco Pereira et al., 2023). A Mediterranean study integrating ICESat-2, Sentinel-1, Sentinel-2 and PALSAR-2 found that L-band contributed more than Sentinel-2 while C-band polarisations added little (GIScience & Remote Sensing, 2022). The consistent message is that **L-band plus spaceborne lidar for calibration** is the strongest combination in Mediterranean forests.

**Global products.** ESA CCI Biomass v6.0 provides 100 m AGB maps for 2007, 2010 and annually 2015-2022 with per-pixel standard deviation, with allometries revised using GEDI and ICESat-2 (Santoro & Cartus, CEDA, v6.0; methodology in Santoro et al., 2021). It is available in Google Earth Engine, which the project already uses. Its relative uncertainty is high in low-biomass, heterogeneous landscapes like the Tell Atlas, so it should be evaluated locally rather than taken as truth. GEDI L4A footprint AGB (Dubayah et al., 2020) covers latitudes up to about 51.6°, so all of Algeria, and offers sparse but independent calibration data.

### 6.2 Biomass consumed and emissions

The standard approach estimates emissions as burned area × fuel load × combustion completeness × emission factor (Seiler & Crutzen, 1980), as implemented in GFED (van der Werf et al., 2017). SAR contributes to three of these terms: a better burned area (Section 4), a pre-fire AGB map (6.1), and a severity map as a proxy for combustion completeness (Section 5). Lohberger et al. (2018) demonstrated the chain at national scale. A more direct approach, differencing pre- and post-fire AGB maps derived from L-band, has been explored in disturbance mapping but is limited by the noise of single-date AGB retrievals in low-biomass stands.

### 6.3 Post-fire recovery

Multi-temporal SAR tracks structural recovery after the green-up seen by optical indices has saturated. Minchella et al. (2009) used ERS C-band VV time series to monitor the recovery of the Castel Fusano pine forest near Rome after the 2000 fire, and Tanase et al. (2011) showed L-band backscatter recovered more slowly than C-band in regrowing Mediterranean pine stands, consistent with L-band tracking woody rather than foliar recovery. This is the mechanism by which the project can separate shrub regrowth (fast, low biomass) from tree recovery (slow) in Aleppo pine and cork oak stands, with direct relevance to post-fire reforestation planning.

### 6.4 The BIOMASS mission

BIOMASS, ESA's 7th Earth Explorer, launched on 29 April 2025 and began operations in November 2025. It carries the first spaceborne fully polarimetric P-band (435 MHz) SAR and will produce AGB and forest height at 200 m and disturbance maps at 50 m (Quegan et al., 2019; Le Toan et al., 2011). Two caveats for the project: (1) coverage is constrained by the US Space Object Tracking Radar, so whether and when the Tell Atlas is acquired must be checked against ESA's acquisition plan; and (2) the mission is designed for dense forests, so its 200 m products will be coarse relative to Algerian stand sizes. A secondary BIOMASS objective, subsurface imaging in arid environments, is relevant to Algeria but outside this project's scope.

---

## 7. State of the art for Algeria and the Maghreb

The searchable literature on Algerian wildfires is growing but is **entirely optical or thermal** so far:

- **Long fire histories.** Kouachi et al. (2024) reconstructed NEALGEBA, a 30 m Landsat burned area record for northeastern Algeria for 1984-2023 in Google Earth Engine, following international validation standards.
- **Severity.** Zikiou et al. (2024), Akfadou forest (Sentinel-2, PlanetScope, SVM/CNN); Boulghobra et al. (2021), Khenchela (Sentinel-2 burn ratios); further dNBR studies in El Tarf and Beni Salah.
- **Statistics.** Reported burned area for 2021 ranges widely by source (EFFIS/GWIS figures near 24,000 ha against satellite estimates around 132,000 ha), illustrating that "burned area" in Algeria is method dependent. The dashboard's own MCD64A1 record is one more estimate, and SAR provides an independent one.

In the searches made for this review, **no peer-reviewed study was found that uses Sentinel-1 or L-band SAR for burned area, severity or biomass in Algeria.** Results from the Mediterranean (Spain, Sardinia, Italy, Chile) are the closest evidence base. This is the principal gap the fellowship can fill.

---

## 8. Missions and datasets available in 2026

| Mission / dataset | Band | Resolution | Revisit / period | Use in the project | Access |
|---|---|---|---|---|---|
| Sentinel-1A, -1C, -1D | C (VV+VH over land) | ~10 m GRD, ~5×20 m SLC | 6-day repeat with two satellites; 12-day 2022-2024 | Burned area, progression, coherence, recovery | Free; GEE `COPERNICUS/S1_GRD`; SLC via Copernicus Data Space |
| ALOS-2 PALSAR-2 | L (HH+HV) | 25 m annual mosaics; 3-10 m scenes | Annual mosaics; scenes on request | Pre-fire AGB, severity, recovery | Mosaics free in GEE; scenes via JAXA/ESA TPM |
| NISAR | L (global), S (selected areas) | ~10 m class | 12-day | AGB, disturbance, severity | Free (launched 30 July 2025) |
| SAOCOM-1A/1B | L (full pol) | 10-50 m | 8-16 days | L-band polarimetry | ESA TPM / CONAE |
| BIOMASS | P (full pol) | 200 m AGB, 50 m disturbance | Tomographic then interferometric phases | AGB calibration at coarse scale | ESA (coverage to verify) |
| ROSE-L | L | ~5-10 m | Planned late 2020s | Continuity of L-band in Copernicus | Future |
| ESA CCI Biomass v6.0 | Product | 100 m | 2007, 2010, 2015-2022 | Fuel load prior, baseline for change | GEE, CEDA |
| GEDI L4A / L4B | Lidar | 25 m footprints / 1 km grid | 2019-2023, resumed | AGB calibration and validation | GEE, ORNL DAAC |
| MCD64A1, FIRMS | Optical / thermal | 500 m / 375 m | Daily / monthly | Already in dashboard: reference and fire attribution | GEE, NASA |

ESA Third Party Missions (TPM) access to PALSAR-2 and SAOCOM, and Copernicus Contributing Missions access to commercial X-band (ICEYE, Capella) for rapid tasking during a major event, are realistic routes under an ESA fellowship.

---

## 9. Research gaps and opportunities for the fellowship

1. **No SAR baseline for Algerian fires.** Applying and validating Sentinel-1 burned-area methods (RBR, Reed-Xiaoli + FIRMS, MTC coherence) over the 2017-2025 seasons would produce the first radar-based burned area record for the country, directly comparable to MCD64A1 and to Landsat-based NEALGEBA.
2. **Terrain.** The Tell Atlas is steeper than most Mediterranean SAR test sites. Quantifying accuracy as a function of slope, aspect and orbit geometry, and testing ascending-descending fusion, is a publishable contribution in its own right.
3. **Small and agricultural fires.** MCD64A1 underestimates the many small fires in cropland-maquis mosaics. Sentinel-1 can quantify this omission by commune, which the dashboard can display.
4. **Progression under smoke.** Reconstructing daily-to-multiday progression of the August 2021 and July 2023 events from Sentinel-1, tied to FIRMS detections and the fire-weather layer, would show what SAR could have provided to suppression services.
5. **Severity without field data.** No Algerian SAR severity calibration exists. A small CBI field campaign in recent burns (Béjaïa, Tizi Ouzou, El Tarf), combined with Sentinel-2 dNBR as an intermediate reference, would allow C- and L-band RBR calibration for Aleppo pine, cork oak and maquis.
6. **Biomass at risk and consumed.** A local AGB map from PALSAR-2 (and NISAR from 2026) calibrated with GEDI L4A and Algerian forest inventory plots, compared with CCI Biomass v6.0, would let the dashboard report biomass burned and emissions by commune and year, a quantity currently absent from national reporting.
7. **Structural recovery.** C- versus L-band recovery trajectories distinguish shrub regrowth from tree recovery, informing reforestation priorities.
8. **Fuel moisture.** Whether Sentinel-1 helps LFMC estimation in North African maquis is unresolved given contradictory evidence (Rao et al., 2020 versus the Mediterranean results). This is a higher-risk, higher-reward strand.

---

## 10. A methodological pathway that builds on this repository

The existing pipeline (GEE export → Parquet → Streamlit) can absorb SAR with modest changes:

1. **GEE export, Sentinel-1.** In `gee_export.js`, add a Sentinel-1 branch: `COPERNICUS/S1_GRD`, IW, VV+VH, both orbit directions; terrain-flattened gamma-nought; pre-fire median (e.g. June) and post-fire median (e.g. late September, before the first rains) per year; compute VH RBR and a burned mask; reduce to the same ADM2 polygons and land-cover classes already used for MCD64A1.
2. **Fire attribution.** Use the FIRMS ignitions already prepared by `prepare_ignitions.py` as the thermal constraint, following Belenguer-Plomer et al. (2019), to separate fire-driven backscatter change from harvest, agriculture and moisture.
3. **Biomass layer.** Export CCI Biomass v6.0 and PALSAR-2 annual mosaic statistics per commune; calibrate an L-band AGB model with GEDI L4A footprints; report pre-fire AGB inside SAR and MCD64A1 burned areas.
4. **Dashboard.** Add a SAR section with: Sentinel-1 versus MCD64A1 burned area by commune; biomass burned and emissions estimates with uncertainty; and case-study progression maps for 2021 and 2023.
5. **Validation.** Sentinel-2 dNBR perimeters, NEALGEBA, EFFIS/GWIS perimeters, CEMS activations where available, and field CBI plots.

---

## References

Entries marked † were checked against publisher or bibliographic records while preparing this review; the others are standard references in the field and should be checked for volume and page details before submission.

- Ban, Y., Zhang, P., Nascetti, A., Bevington, A. R., & Wulder, M. A. (2020). Near real-time wildfire progression monitoring with Sentinel-1 SAR time series and deep learning. *Scientific Reports*, 10, 1322. https://doi.org/10.1038/s41598-019-56967-x †
- Belenguer-Plomer, M. A., Tanase, M. A., Fernandez-Carrillo, A., & Chuvieco, E. (2019). Burned area detection and mapping using Sentinel-1 backscatter coefficient and thermal anomalies. *Remote Sensing of Environment*, 233, 111345. https://doi.org/10.1016/j.rse.2019.111345 †
- Belenguer-Plomer, M. A., Tanase, M. A., Chuvieco, E., & Bovolo, F. (2021). CNN-based burned area mapping using radar and optical data. *Remote Sensing of Environment*, 260, 112468. †
- Belenguer-Plomer, M. A., & Pettinari, M. L. (2019). *ESA CCI ECV Fire Disturbance: Product User Guide, Sentinel-1 South America (FireCCIS1SA10)*, v1.0. ESA Climate Change Initiative. †
- Boulghobra, N., et al. (2021). Sentinel-2 imagery and burn ratios for assessing the July 5, 2021 wildfires severity in the region of Khenchela (northeast Algeria). *Geographia Technica* (2021; check volume and pages). †
- Bouvet, A., Mermoz, S., Le Toan, T., Villard, L., Mathieu, R., Naidoo, L., & Asner, G. P. (2018). An above-ground biomass map of African savannahs and woodlands at 25 m resolution derived from ALOS PALSAR. *Remote Sensing of Environment*, 206, 156-173. https://doi.org/10.1016/j.rse.2017.12.030 †
- Chuvieco, E., et al. (2019). Historical background and current developments for mapping burned area from satellite Earth observation. *Remote Sensing of Environment*, 225, 45-64.
- Donezar, U., et al. (2019). Applicability of the multitemporal coherence approach to Sentinel-1 for the detection and delineation of burnt areas in the context of the Copernicus Emergency Management Service. *Remote Sensing*, 11(22), 2607. https://doi.org/10.3390/rs11222607 †
- Dubayah, R., et al. (2020). The Global Ecosystem Dynamics Investigation: High-resolution laser ranging of the Earth's forests and topography. *Science of Remote Sensing*, 1, 100002.
- Giglio, L., Boschetti, L., Roy, D. P., Humber, M. L., & Justice, C. O. (2018). The Collection 6 MODIS burned area mapping algorithm and product. *Remote Sensing of Environment*, 217, 72-85.
- Gimeno, M., & San-Miguel-Ayanz, J. (2004). Evaluation of RADARSAT-1 data for identification of burnt areas in Southern Europe. *Remote Sensing of Environment*, 92(3), 370-375.
- Imperatore, P., Azar, R., Calò, F., Stroppiana, D., Brivio, P. A., Lanari, R., & Pepe, A. (2017). Effect of the vegetation fire on backscattering: An investigation based on Sentinel-1 observations. *IEEE JSTARS*, 10(10), 4478-4492. https://doi.org/10.1109/JSTARS.2017.2717039 †
- Kasischke, E. S., Bourgeau-Chavez, L. L., & French, N. H. F. (1994). Observations of variations in ERS-1 SAR image intensity associated with forest fires in Alaska. *IEEE Transactions on Geoscience and Remote Sensing*, 32(1), 206-210.
- Kouachi, M. E., Khairoun, A., Moghli, A., Rahmani, S., Mouillot, F., Baeza, M. J., & Moutahir, H. (2024). Forty-year fire history reconstruction from Landsat data in Mediterranean ecosystems of Algeria following international standards. *Remote Sensing*, 16(13), 2500. https://doi.org/10.3390/rs16132500 †
- Le Toan, T., et al. (2011). The BIOMASS mission: Mapping global forest biomass to better understand the terrestrial carbon cycle. *Remote Sensing of Environment*, 115(11), 2850-2860.
- Lohberger, S., Stängel, M., Atwood, E. C., & Siegert, F. (2018). Spatial evaluation of Indonesia's 2015 fire-affected area and estimated carbon emissions using Sentinel-1. *Global Change Biology*, 24(2), 644-654. https://doi.org/10.1111/gcb.13841 †
- Mermoz, S., Réjou-Méchain, M., Villard, L., Le Toan, T., Rossi, V., & Gourlet-Fleury, S. (2015). Decrease of L-band SAR backscatter with biomass of dense forests. *Remote Sensing of Environment*, 159, 307-317.
- Minchella, A., Del Frate, F., Capogna, F., Anselmi, S., & Manes, F. (2009). Use of multitemporal SAR data for monitoring vegetation recovery of Mediterranean burned areas. *Remote Sensing of Environment*, 113(3), 588-597. https://doi.org/10.1016/j.rse.2008.11.004 †
- Mitchard, E. T. A., et al. (2009). Using satellite radar backscatter to predict above-ground woody biomass: A consistent relationship across four different African landscapes. *Geophysical Research Letters*, 36, L23401.
- Quegan, S., et al. (2019). The European Space Agency BIOMASS mission: Measuring forest above-ground biomass from space. *Remote Sensing of Environment*, 227, 44-60. https://doi.org/10.1016/j.rse.2019.03.032 †
- Rao, K., Williams, A. P., Fortin Flefil, J., & Konings, A. G. (2020). SAR-enhanced mapping of live fuel moisture content. *Remote Sensing of Environment*, 245, 111797. https://doi.org/10.1016/j.rse.2020.111797 †
- Rashkovetsky, D., Mauracher, F., Langer, M., & Schmitt, M. (2021). Wildfire detection from multisensor satellite imagery using deep semantic segmentation. *IEEE JSTARS*, 14, 7001-7016.
- Santoro, M., et al. (2021). The global forest above-ground biomass pool for 2010 estimated from high-resolution satellite observations. *Earth System Science Data*, 13, 3927-3950.
- Santoro, M., & Cartus, O. (v6.0). *ESA Biomass Climate Change Initiative (Biomass_cci): Global datasets of forest above-ground biomass for the years 2007, 2010, 2015-2022, v6.0*. NERC EDS CEDA. https://doi.org/10.5285/95913ffb6467447ca72c4e9d8cf30501 †
- Seiler, W., & Crutzen, P. J. (1980). Estimates of gross and net fluxes of carbon between the biosphere and the atmosphere from biomass burning. *Climatic Change*, 2, 207-247.
- Small, D. (2011). Flattening gamma: Radiometric terrain correction for SAR imagery. *IEEE Transactions on Geoscience and Remote Sensing*, 49(8), 3081-3093.
- Tanase, M. A., Santoro, M., de la Riva, J., Pérez-Cabello, F., & Le Toan, T. (2010a). Sensitivity of X-, C-, and L-band SAR backscatter to burn severity in Mediterranean pine forests. *IEEE Transactions on Geoscience and Remote Sensing*, 48(10), 3663-3675. https://doi.org/10.1109/TGRS.2010.2049653 †
- Tanase, M. A., Santoro, M., Wegmüller, U., de la Riva, J., & Pérez-Cabello, F. (2010b). Properties of X-, C- and L-band repeat-pass interferometric SAR coherence in Mediterranean pine forests affected by fires. *Remote Sensing of Environment*, 114(10), 2182-2194.
- Tanase, M. A., de la Riva, J., Santoro, M., Pérez-Cabello, F., & Kasischke, E. (2011). Sensitivity of SAR data to post-fire forest regrowth in Mediterranean and boreal forests. *Remote Sensing of Environment*, 115(8), 2075-2085.
- Tanase, M. A., Kennedy, R., & Aponte, C. (2015a). Radar Burn Ratio for fire severity estimation at canopy level: An example for temperate forests. *Remote Sensing of Environment*, 170, 14-31. †
- Tanase, M. A., Kennedy, R., & Aponte, C. (2015b). Fire severity estimation from space: A comparison of active and passive sensors and their synergy for different forest types. *International Journal of Wildland Fire*, 24(8), 1062-1075. †
- van der Werf, G. R., et al. (2017). Global fire emissions estimates during 1997-2016. *Earth System Science Data*, 9, 697-720.
- Velasco Pereira, E. A., Varo Martínez, M. A., Ruiz Gómez, F. J., & Navarro-Cerrillo, R. M. (2023). Temporal changes in Mediterranean pine forest biomass using synergy models of ALOS PALSAR-Sentinel 1-Landsat 8 sensors. *Remote Sensing*, 15(13), 3430. https://doi.org/10.3390/rs15133430 †
- Zhang, P., Ban, Y., & Nascetti, A. (2021). Learning U-Net without forgetting for near real-time wildfire monitoring by the fusion of SAR and optical time series. *Remote Sensing of Environment*, 261, 112467. https://doi.org/10.1016/j.rse.2021.112467 †
- Zikiou, N., Rushmeier, H., Capel Tuñón, M. I., Kandakji, T., Rios, N., & Lahdir, M. (2024). Remote sensing and machine learning for accurate fire severity mapping in northern Algeria. *Remote Sensing*, 16(9), 1517. https://doi.org/10.3390/rs16091517 †

**Studies cited by venue only (authors to be added before submission):**

- Assessment of forest above-ground biomass estimation using multi-temporal C-band Sentinel-1 and polarimetric L-band PALSAR-2 data. *Remote Sensing* (2018), 10(9), 1424. †
- Assessing Sentinel-2, Sentinel-1, and ALOS-2 PALSAR-2 data for large-scale wildfire-burned area mapping: Insights from the 2017-2019 Canada wildfires. *Remote Sensing* (2024), 16(3), 556. https://doi.org/10.3390/rs16030556 †
- An unsupervised saliency-guided deep convolutional neural network for accurate burn mapping from Sentinel-1 SAR data. *Remote Sensing* (2023), 15(5), 1184. https://doi.org/10.3390/rs15051184 †
- Wildfire scar detection in Mediterranean Chile using Sentinel-1 InSAR coherence and machine learning: The 2017 "Las Máquinas" megafire. *Remote Sensing*, 18(18), 3105. https://doi.org/10.3390/rs18183105 †
- Aboveground biomass mapping by integrating ICESat-2, Sentinel-1, Sentinel-2, ALOS2/PALSAR2, and topographic information in Mediterranean forests. *GIScience & Remote Sensing* (2022). https://doi.org/10.1080/15481603.2022.2115599 †
- Live fuel moisture content estimation in Mediterranean vegetation with and without Sentinel-1. *Forests* (2022), 13(11), 1846 (title to confirm). †

**Mission and data sources:** ESA BIOMASS mission description (earth.esa.int/eogateway/missions/biomass); ESA, "Sentinel-1D reaches orbit on Ariane 6" (November 2025); NASA/JPL NISAR mission overview; ESA Fire CCI burned area products (climate.esa.int/en/projects/fire/data); Google Earth Engine catalog entry for ESA CCI Above-Ground Biomass v6.0.

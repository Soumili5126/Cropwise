# Phase 4.6: Alternative agricultural data source research

## Outcome

No independent alternative daily arrival source for Nadia passed the initial access and metadata checks. AGMARKNET is the most authoritative upstream candidate, but this investigation did not acquire a Nadia arrival response with a per-record unit and original publication/revision timestamp. A bounded official AGMARKNET report excerpt yielded three West Bengal onion state-total records for 2018–21, explicitly in tonnes; it is not Nadia or market-level data, and no row publication time is stated. The direct request to the indexed onion commodity-profile URL returned an AGMARKNET 2.0 HTML application shell rather than a report; the exact response and SHA-256 are preserved in `research/west_bengal/alternative_source_research/raw/`. The excerpt transcription and its retrieval limitations are preserved in `research/west_bengal/alternative_source_research/samples/`. CEDA remains a useful descriptive wrapper over AGMARKNET-origin quantities, not an independent source. Its 4,810 existing Nadia onion observations remain unit-unknown, unvarietized and untimed for historical availability; they are not forecasting features.

The official AGMARKNET manual documents a daily arrivals and prices entry workflow. It also says local arrival units can differ and a conversion formula is required to express the DMI standard (tonne or number). This is evidence about the system workflow, not proof of the unit or conversion used for a particular CEDA row. The manual does not establish a historical row-level publication/revision log. Consequently, AGMARKNET/CEDA arrivals qualify for descriptive research only with the currently accessible fields. [AGMARKNET manual](https://www.agmarknet.gov.in/DailyDataEntry/UserManual.pdf#page=7), [CEDA API documentation](https://api.ceda.ashoka.edu.in/documentation/).

## Source comparison

Machine-readable detailed profiles and the two bounded access attempts are in `research/west_bengal/alternative_source_research/source_inventory.json`.

| Source | What it can provide | Key metadata found | Assessment |
|---|---|---|---|
| AGMARKNET / DMI | Daily market arrivals and prices; report excerpt also gives state aggregate totals | Three West Bengal onion aggregate periods, 2018–21, in tonnes; no Nadia market IDs, variety or row publication timestamp | Best upstream arrival candidate; the bounded sample supports state-level description only, not Nadia market qualification |
| CEDA AGMARKNET quantities API | Existing Nadia market/date/crop arrivals | 4,810 locally preserved rows over 2022 and 2024–25 snapshots; exact market labels; no unit, variety, first-published time or revision time | Descriptive only; same upstream feed, so not independent corroboration |
| Data.gov.in variety-wise prices | Daily minimum/maximum/modal mandi price and variety | Price unit is rupees/quintal; exact market, commodity, variety and observation date; no row publication time verified | Useful price cross-check, not an arrivals source. [Resource](https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity) |
| West Bengal Directorate of Horticulture | Annual district area and crop production | 2021–22 and 2022–23 Nadia onion rows already independently checked against official tables: area thousand ha, production thousand MT; no season in the table; no block quantities | Best production source. Potential historical feature research only after estimate release/availability dates are aligned. [Directorate statistics listing](https://wbfpih.wb.gov.in/directorate?id=2), [2021–22 estimate](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/1352888335_1684762845.pdf), [2022–23 estimate](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf) |
| Nadia Food Processing Industries Survey | Historical district crop context and top-five growing-block map | Names Karimpur-I, Chapra, Krishnaganj, Nakashipara and Krishnagar-I for onion; no per-block quantities; survey vintage/ranking basis unresolved | Descriptive evidence only; no current numeric block output or weather coordinates. [Survey, page 12](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/431498314_1484834249.pdf#page=12) |
| NATMO Nadia District Planning Map Series | Administrative/block mapping service | Catalog lists Nadia WMS, vector metadata, UTM Zone 45N, 1:250,000 scale, mapping year 2015, metadata modified in 2021 | Promising geometry lead, but no validated downloadable block geometry was acquired and it is not crop-specific. Keep weather status unmapped. [NATMO metadata](https://www.geoportal.natmo.gov.in/dataset/nadia) |
| OGD Meghalaya monthly arrivals (2012) | Monthly state agriculture arrivals | Search listing only; wrong state and no schema or units sampled | Rejected for Nadia. [OGD market resource search](https://data.gov.in/search?title=market) |

OGD search also surfaced a one-month December 2018 onion arrival/price resource for a local market in Andhra Pradesh. It is outside Nadia and was not sampled, so it cannot validate Nadia market units or continuity. West Bengal agricultural marketing authorities remain an important lead, but no public Nadia daily arrivals endpoint or export schema was located during this bounded research.

## Production and weather geography

West Bengal's official horticulture estimates remain the best located district production source. Existing Nadia onion values are 3.670 thousand hectares and 74.577 thousand tonnes for 2021–22, and 3.655 thousand hectares and 74.330 thousand tonnes for 2022–23. Those official tables provide annual district estimates, not block output; the source does not name a season. The yield values in other project summaries are calculated, not source-reported. The department portal lists newer estimate releases, but the attempt to download one official PDF timed out; no new raw estimate artifact or changed transcription was published.

The Nadia survey confirms five historically named onion-growing blocks, and its own surrounding text cites older administrative references. It does not report individual onion production values. NATMO's public metadata improves the GIS lead: the Nadia catalogue advertises a WMS and describes block/admin features with vector metadata, scale 1:250,000, UTM Zone 45N and mapping year 2015. The map service/metadata are not equivalent to an acquired, validated boundary file. No block polygon, centroid or crop-growing coordinate was generated. The weather mapping remains **unmapped**; no NASA POWER grid point was selected. The market is not substituted for production geography.

## Sample retrieval and provenance

The bounded arrival sample is three state-level onion totals shown in the official [AGMARKNET Onion Commodity Profile, page 18](https://agmarknet.gov.in/Others/Onion.pdf#page=18). The report's table labels the quantities in tonnes and gives periods September–August. Since the current direct URL returned only a 1,003-byte HTML shell, the machine-readable sample is explicitly marked as an indexed excerpt transcription; raw PDF bytes are not locally preserved. This sample therefore does not pass the Nadia market-grain or issue-time qualification. The separate official 2022–23 estimate PDF download timed out at 30 seconds; its row was already present in the local Phase 4.1 validation table and was cross-checked against the official indexed PDF table content. Full raw responses were not fabricated. No existing CEDA snapshots or immutable qualification bundles were modified.

This result means no alternative market-arrival source was proven better in this phase. The best candidate remains direct AGMARKNET/DMI access because it is the authoritative upstream reporting system; the best accessible contextual supply data remains CEDA's existing daily records, strictly descriptive. For production, the West Bengal Directorate of Horticulture is the best candidate. For spatial geometry, NATMO is the best lead, pending an actual block geometry download and validation.

## Reusable qualification helper

`ml_engine/agriculture/source_qualification.py` defines a research-only metadata profile, conservative source classification, sample-record checks for exact market labels/units/date semantics/timezone-aware publication timestamps, and stable SHA-256 provenance hashing. It is not imported by prediction services or data refresh. Its tests cover missing units, timestamp evidence, exact market identity and provenance stability.

## Limitations and next evidence needed

- Get a working AGMARKNET/DMI arrival export or API response for a Nadia onion market and preserve the raw response.
- Require unit and local-to-standard conversion evidence for each row or a documented stable market/commodity conversion key.
- Obtain original publish/update/revision timestamps or an archived feed proving availability at each historical forecast issue time.
- Check availability and reuse terms for any direct state marketing-board export.
- Request or download NATMO block vector data with layer identifiers, CRS metadata and a reproducible geometry validation; then separately establish which block is a current onion production location.
- Acquire and verify newer district production documents before adding rows; do not infer block quantities or release dates.

No supply features, model, model registry, production data, API, frontend or weather dataset was changed.

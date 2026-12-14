"""Soil strength and tractor risk labels, calculated from soil properties and moisture.

Strength model: the regression implemented in Terranimo (Schjønning, Lamandé, De Pue,
Cornelis, Labouriau and Keller, 2023, "The challenge in estimating soil compressive strength
for use in risk assessment of soil compaction in field traffic", Advances in Agronomy 178:61-105,
doi:10.1016/bs.agron.2022.11.003), with
coefficients as printed in the CEDR ROADSOIL report, Deliverable D2.2-3.2 (2023):

    pclog = 0.726 log10(PSS) + 0.417 BD + 4.654 SOM - 0.220 Clay log10(PSS)
    PCS   = 1.12 * 10**pclog      [kPa]
    PSS   = suction * saturation  [hPa]

The report's text extraction shows "PCS = 1.12 pclog" and defines PSS with water
content. The article's abstract defines PSS as water suction times degree of
saturation. The 10** back-transform follows from pclog being log10(PCS). Check both
against the full article if you get access.

The regression explains 39% of the variation and was fitted at suctions of 50-300 hPa
(pF 1.7-2.5) and clay of 0.02-0.38 kg/kg, so values outside that range are extrapolated.

Risk classes: compaction occurs when wheel stress exceeds soil strength (Schjønning, Lamandé
and Thorsøe, 2019, DCA report 155), so stress/strength below 1 is low risk. The split between
medium (1 to 1.5) and high (above 1.5) is this project's own choice; no published cut-off was
found. It hardly matters, because only "low" counts as safe.
"""

import numpy as np

# Reference machine: rear wheel of the 170 HP tractor in the Terranimo sample report
# (Michelin 580/70R38, 5402 kg wheel load, 1.8 bar). Vertical stress at 0.4 m depth.
# This value came from a field-capacity simulation, so it does not vary with moisture here.
REFERENCE_STRESS_KPA = 120.0

LOW_RISK_LIMIT = 1.0
HIGH_RISK_LIMIT = 1.5


def precompression_stress(suction_hpa, saturation, bulk_density, organic_matter, clay):
    """Soil strength in kPa. Organic matter and clay are fractions (kg/kg), not percent."""
    log_pss = np.log10(np.asarray(suction_hpa, dtype=float) * np.asarray(saturation, dtype=float))
    pclog = (
        0.726 * log_pss
        + 0.417 * np.asarray(bulk_density, dtype=float)
        + 4.654 * np.asarray(organic_matter, dtype=float)
        - 0.220 * np.asarray(clay, dtype=float) * log_pss
    )
    return 1.12 * 10.0**pclog


def risk_class(strength_kpa, stress_kpa=REFERENCE_STRESS_KPA):
    """0 = low risk, 1 = medium risk, 2 = high risk."""
    ratio = stress_kpa / np.asarray(strength_kpa, dtype=float)
    return np.where(ratio < LOW_RISK_LIMIT, 0, np.where(ratio <= HIGH_RISK_LIMIT, 1, 2))


if __name__ == "__main__":
    print("Clay  suction  saturation  strength_kPa  risk")
    for clay in (0.05, 0.127, 0.25):
        for suction, saturation in ((50, 0.9), (100, 0.8), (300, 0.65)):
            strength = float(precompression_stress(suction, saturation, 1.5, 0.02, clay))
            print(f"{clay:4.2f}  {suction:7d}  {saturation:10.2f}  {strength:12.0f}  {int(risk_class(strength))}")

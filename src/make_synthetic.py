"""Synthetic stand-in for the Kaggle "Crop Yield in Indian States" dataset.

Same columns as crop_yield.csv (Crop, Crop_Year, Season, State, Area, Production,
Annual_Rainfall, Fertilizer, Pesticide, Yield) so every pipeline step can be tested
without the real file. The true rainfall coefficient is KNOWN, which lets the unit
test check that the analysis recovers it (this is the Task 1 "synthetic-data
pipeline test").
"""
import numpy as np
import pandas as pd

STATES = ["Andhra Pradesh", "Assam", "Bihar", "Gujarat", "Haryana", "Karnataka",
          "Kerala", "Madhya Pradesh", "Maharashtra", "Odisha", "Punjab", "Rajasthan",
          "Tamil Nadu", "Uttar Pradesh", "West Bengal", "Telangana", "Chhattisgarh",
          "Jharkhand", "Himachal Pradesh", "Uttarakhand"]
# crop -> (base yield t/ha, fertilizer responsiveness multiplier)
CROPS = {"Rice": (2.2, 1.2), "Wheat": (2.6, 1.3), "Maize": (2.4, 1.2), "Jowar": (1.0, 0.7),
         "Bajra": (1.1, 0.7), "Ragi": (1.3, 0.8), "Gram": (0.9, 0.5), "Arhar/Tur": (0.8, 0.5),
         "Groundnut": (1.2, 0.8), "Soyabean": (1.1, 0.7), "Sugarcane": (60.0, 1.0),
         "Cotton(lint)": (0.4, 0.9), "Potato": (18.0, 1.1), "Onion": (14.0, 1.0),
         "Sesamum": (0.5, 0.5), "Rapeseed &Mustard": (1.0, 0.8), "Banana": (28.0, 1.0),
         "Moong(Green Gram)": (0.5, 0.5), "Urad": (0.5, 0.5), "Sunflower": (0.9, 0.7)}
SEASONS = ["Kharif", "Rabi", "Whole Year", "Summer", "Autumn", "Winter"]
TRUE_RAIN_COEF = 0.0003  # log-yield change per mm of annual rainfall (the preregistered exposure)
TRUE_ELASTICITY = 0.12   # log(yield) change per 1 log-unit of fertilizer/ha (before crop multiplier)


def make_synthetic(n_rows=12000, seed=42, elasticity=TRUE_ELASTICITY):
    rng = np.random.default_rng(seed)
    state_eff = dict(zip(STATES, rng.normal(0, 0.15, len(STATES))))
    state_fert = dict(zip(STATES, rng.uniform(40, 170, len(STATES))))
    state_rain = dict(zip(STATES, rng.uniform(600, 2400, len(STATES))))
    years = np.arange(1997, 2021)
    # state-year level inputs (as in the real data, fertilizer/ha is a state-year quantity)
    sy = {}
    for s in STATES:
        for y in years:
            fert = state_fert[s] * (1 + 0.025 * (y - 1997)) * rng.lognormal(0, 0.12)
            rain = state_rain[s] * rng.lognormal(0, 0.12)
            sy[(s, y)] = (fert, rain)
    crops = list(CROPS)
    rows = []
    for _ in range(n_rows):
        s = STATES[rng.integers(len(STATES))]
        y = int(rng.choice(years))
        c = crops[rng.integers(len(crops))]
        season = SEASONS[rng.choice(len(SEASONS), p=[.38, .27, .15, .08, .06, .06])]
        fert, rain = sy[(s, y)]
        base, resp = CROPS[c]
        pest_ha = max(0.02, 0.004 * fert * rng.lognormal(0, 0.35))
        area = float(rng.lognormal(9.5, 1.3))
        log_y = (np.log(base) + elasticity * resp * (np.log(fert) - np.log(100))
                 + TRUE_RAIN_COEF * (rain - 1200)
                 + state_eff[s] + 0.007 * (y - 2008) + rng.normal(0, 0.22))
        yld = float(np.exp(log_y))
        rows.append((c, y, season.ljust(10), s, area, yld * area, rain, fert * area, pest_ha * area, yld))
    df = pd.DataFrame(rows, columns=["Crop", "Crop_Year", "Season", "State", "Area", "Production",
                                     "Annual_Rainfall", "Fertilizer", "Pesticide", "Yield"])
    return df


if __name__ == "__main__":
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "crop_yield_synthetic.csv"
    make_synthetic().to_csv(out, index=False)
    print("wrote", out)

"""Project-wide paths, IPCC GWP constants, geopolitical bloc mappings, and palette."""

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = REPO_ROOT / "data" / "raw" / "global_greenhouse_gas_emission_from_agriculture.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIG_DIR = REPO_ROOT / "reports" / "figures"

RANDOM_STATE = 42
PRIMARY_GWP = "AR6_100"

# IPCC Global Warming Potentials (CO2 = 1.0)
# AR6_100 uses non-fossil (biogenic) CH4 = 27.0 per IPCC AR6 WG1 Table 7.15.
GWP = {
    "AR6_100": {"CO2": 1.0, "CH4": 27.0, "N2O": 273.0},
    "AR5_100": {"CO2": 1.0, "CH4": 28.0, "N2O": 265.0},
    "AR6_20": {"CO2": 1.0, "CH4": 79.7, "N2O": 273.0},
}

# Reconstructed 1990-boundary geopolitical blocs for the 40 dissolved/successor entities
BLOC_MEMBERS = {
    "Former USSR": [
        "USSR", "Armenia", "Azerbaijan", "Belarus", "Estonia", "Georgia",
        "Kazakhstan", "Kyrgyzstan", "Latvia", "Lithuania", "Republic of Moldova",
        "Russian Federation", "Tajikistan", "Turkmenistan", "Ukraine", "Uzbekistan",
    ],
    "Former Yugoslavia": [
        "Yugoslav SFR", "Bosnia and Herzegovina", "Croatia", "Slovenia",
        "North Macedonia", "Serbia and Montenegro", "Serbia", "Montenegro",
    ],
    "Former Czechoslovakia": ["Czechoslovakia", "Czechia", "Slovakia"],
    "Former Ethiopia PDR": ["Ethiopia PDR", "Ethiopia", "Eritrea"],
    "Former Sudan": ["Sudan (former)", "Sudan", "South Sudan"],
    "Belgium-Luxembourg": ["Belgium-Luxembourg", "Belgium", "Luxembourg"],
    "Pacific Islands TT": [
        "Pacific Islands Trust Territory", "Marshall Islands",
        "Micronesia (Federated States of)", "Northern Mariana Islands", "Palau",
    ],
}

BLOC_MAP = {
    member: bloc
    for bloc, members in BLOC_MEMBERS.items()
    for member in members
}

PREDECESSOR_AREAS = {
    "USSR",
    "Yugoslav SFR",
    "Serbia and Montenegro",
    "Czechoslovakia",
    "Ethiopia PDR",
    "Sudan (former)",
    "Belgium-Luxembourg",
    "Pacific Islands Trust Territory",
    "Netherlands Antilles (former)",
}

LANDUSE_OUTLIERS = ["Indonesia", "Brazil", "Democratic Republic of the Congo"]

ALL_ZERO_AREAS = [
    "Channel Islands",
    "Guam",
    "Holy See",
    "Monaco",
    "Norfolk Island",
    "Pitcairn",
    "Svalbard and Jan Mayen Islands",
]

GAS_COLORS = {
    "CO2": "#8c564b",
    "CH4": "#1b9e77",
    "N2O": "#7570b3",
    "CO2e": "#2b2d42",
    "nonCO2e": "#e67e22",
}

GAS_LABELS = {
    "CO2": "CO₂",
    "CH4": "CH₄",
    "N2O": "N₂O",
    "CO2e": "Total CO₂e (AR6-100)",
    "nonCO2e": "Non-CO₂ (CH₄ + N₂O)",
}

EXPECTED_RAW_SHAPE = (22216, 17)
EXPECTED_RAW_COLUMNS = [
    "Domain Code", "Domain", "Area Code (M49)", "Area",
    "Element Code", "Element", "Item Code", "Item",
    "Year Code", "Year", "Source Code", "Source",
    "Unit", "Value", "Flag", "Flag Description", "Note",
]

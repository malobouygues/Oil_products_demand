"""Paths, the products, every publication-lag assumption, and the physical assumptions behind the
kerosene burn index and the naphtha feedstock ratio."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB = DATA / "oil.duckdb"

JET = DATA / "US_jet_fuel"
NAPHTHA = DATA / "KR_JP_naphtha"

# months from period end to publication (EIA PSM, JODI)
DEMAND_LAG = {"jet": 2, "naphtha_kr": 2, "naphtha_jp": 2}
LAG = {
    "propane_naphtha": 1,  # Japanese customs
}
# EIA weekly: Wednesday after the week ends
WEEKLY_LAG_DAYS = 6
BURN_LAG_DAYS = 1

# past this a driver goes missing: two skipped customs releases
STALE_DAYS = 125

# stored as context, not fed to the model
CONTEXT = ["product_supplied_weekly", "lpg", "gulf_naphtha", "gulf_propane", "flights",
           "unknown_airport"]

SAMPLE_START = "2000-01-01"
# first year with a year-earlier value
TRAIN_START = "2001-01-01"
BACKTEST_START = "2015-01-01"
# shocks: out of training and of the headline scores
COVID = ("2020-01-01", "2020-12-31")
HORMUZ = ("2026-03-01", "2099-12-31")
EXCLUDE = {"jet": [COVID], "naphtha_kr": [COVID, HORMUZ], "naphtha_jp": [COVID, HORMUZ]}

# OpenSky flights_data4; US airports by ICAO prefix
OPENSKY_START = "2016-01-01"
US_AIRPORTS = ("K", "PA", "PH")
# ICAO type -> OpenAP model, nearest by size when missing
COMMERCIAL_JETS = {
    "A19N": "a19n", "A20N": "a20n", "A21N": "a21n", "A318": "a318", "A319": "a319",
    "A320": "a320", "A321": "a321", "A332": "a332", "A333": "a333", "A339": "a333",
    "A343": "a343", "A346": "a343", "A359": "a359", "A35K": "a359", "A388": "a388",
    "A306": "b763", "A310": "b763",  # OpenAP's own A300/A310 burn implausibly
    "BCS1": "e195", "BCS3": "a319",  # A220, by take-off weight
    "B712": "e195",
    "B733": "b733", "B734": "b734", "B735": "b735", "B736": "b737", "B737": "b737",
    "B738": "b738", "B739": "b739", "B37M": "b37m", "B38M": "b38m", "B39M": "b39m",
    "B3XM": "b3xm", "B744": "b744", "B748": "b748", "B752": "b752", "B753": "b752",
    "B762": "b762", "B763": "b763", "B764": "b763", "B772": "b772", "B77L": "b77l",
    "B773": "b773", "B77W": "b77w", "B788": "b788", "B789": "b789", "B78X": "b789",
    "MD11": "md11", "MD88": "b738", "MD90": "b738",
    "CRJ2": "crj2", "CRJ7": "e170", "CRJ9": "crj9", "CRJX": "crj9",
    "E135": "e145", "E145": "e145", "E170": "e170", "E75L": "e75l", "E75S": "e75l",
    "E190": "e190", "E195": "e195", "E290": "e290", "E295": "e195",
}
# take-off at 85% of MTOW, assumed
TAKEOFF_MASS = 0.85
CRUISE_KM = [100, 300, 600, 1000, 1500, 2500, 4000, 6000, 8000, 10000, 12000]
# 0.80 kg/l x 158.987 l
KG_PER_BARREL = 127.2
# OpenSky outages, UTC (Trino documentation)
OPENSKY_OUTAGES = [
    ("2023-01-02 23:00", "2023-01-03 10:00"), ("2023-01-18 11:00", "2023-01-23 07:00"),
    ("2023-06-21 13:00", "2023-06-21 22:00"), ("2023-11-15 06:00", "2023-11-16 08:00"),
    ("2023-11-20 01:00", "2023-11-20 03:00"), ("2023-12-02 08:00", "2023-12-05 03:00"),
    ("2024-05-20 10:00", "2024-05-21 05:00"), ("2026-01-02 19:00", "2026-01-03 18:00"),
    ("2026-01-24 08:00", "2026-01-24 17:00")]
# undocumented lost days: < 50% of usual departures or > 40% unplaced
LOST_FLIGHTS = 0.5
LOST_UNKNOWN = 0.4
# OpenSky reprocessing, decoder fixes
OPENSKY_REPROCESSED = "2026-08-13"
# minimum days in the 28-day mean
BURN_MIN_DAYS = 21

# Japanese customs codes, renumbered in 2012 and 2016
CUSTOMS = {"271011181": "naphtha", "271012181": "naphtha",   # to 2011, from 2012
           "271112010": "propane", "271112020": "propane",   # to 2015
           "271112000": "propane",                           # from 2016
           "271113010": "butane", "271113020": "butane"}
# Gulf countries, customs codes
GULF = [133, 134, 135, 137, 138, 140, 141, 147]
# marked on the charts only
KOREA_CUTS = {"2026-02-01": "Daesan restructuring approved", "2026-07-01": "Yeosu approved"}

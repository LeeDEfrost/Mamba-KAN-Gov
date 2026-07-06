"""Curated dataset groups for reporting and prioritization."""

IMMEDIATE_ALGORITHM_BENCHMARK_IDS = [
    "uci_steel",
    "korean_manufacturing_dr",
    "eweld",
    "german_28_companies",
    "spark_karlsruhe",
    "hipe",
]

SOURCE_RENEWABLE_WEATHER_BENCHMARK_IDS = [
    "arpae_perform",
    "nrel_wind_toolkit",
    "nrel_nsrdb",
    "era5_single_levels",
    "noaa_isd",
    "pvdaq",
]

KNOWLEDGE_GRAPH_METADATA_IDS = [
    "fied",
    "global_iron_steel_assets",
    "global_iron_steel_tracker",
    "opsd_renewable_power_plants",
    "pypsa_eur",
    "gridsfm_us_power_grid",
    "scigrid",
]

UCI_STEEL_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/851/"
    "steel+industry+energy+consumption.zip"
)
UCI_STEEL_EXPECTED_CSV = "Steel_industry_data.csv"

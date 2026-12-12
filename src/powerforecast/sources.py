"""Published ERCOT archive URLs, independently followed from ERCOT's index on 2026-10-20.

The link dates are *file directory URLs*, not reliable publication timestamps.
The website can change these links; update from the official index when necessary.
"""

LOAD_INDEX = "https://www.ercot.com/gridinfo/load/load_hist"
LOAD_ARCHIVES = {
    2016: "https://www.ercot.com/files/docs/2017/01/10/native_Load_2016.zip",
    2017: "https://www.ercot.com/files/docs/2018/01/09/native_load_2017.zip",
    2018: "https://www.ercot.com/files/docs/2019/01/07/native_load_2018.zip",
    2019: "https://www.ercot.com/files/docs/2020/01/09/Native_Load_2019.zip",
    2020: "https://www.ercot.com/files/docs/2021/01/12/Native_Load_2020.zip",
    2021: "https://www.ercot.com/files/docs/2021/11/12/Native_Load_2021.zip",
    2022: "https://www.ercot.com/files/docs/2022/02/08/Native_Load_2022.zip",
    2023: "https://www.ercot.com/files/docs/2023/02/09/Native_Load_2023.zip",
    2024: "https://www.ercot.com/files/docs/2024/02/06/Native_Load_2024.zip",
    2025: "https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip",
    2026: "https://www.ercot.com/files/docs/2026/02/10/Native_Load_2026-1-.zip",
}

# Exact ERCOT Public API routes cross-referenced to published gridstatus endpoint definitions.
# Publication-time query fields for renewable/forecast archives need verification against
# the product's API Explorer; an invalid field is not silently replaced.
PRODUCTS = {
    "wind": ("np4-732-cd/wpp_hrly_avrg_actl_fcast", "postedDatetime"),
    "solar": ("np4-737-cd/spp_hrly_avrg_actl_fcast", "postedDatetime"),
    "wind_regions": ("np4-742-cd/wpp_hrly_actual_fcast_geo", "postedDatetime"),
    "solar_regions": ("np4-745-cd/spp_hrly_actual_fcast_geo", "postedDatetime"),
    "load_forecast": ("np3-565-cd/lf_by_model_weather_zone", "postedDatetime"),
    "load_actual_weather_zone": ("np6-345-cd/act_sys_load_by_wzn", "operatingDay"),
    "da_prices": ("np4-190-cd/dam_stlmnt_pnt_prices", "deliveryDate"),
}
# For the provided GS weather-zone source, include the actual weather-zone report.
DEFAULT_PRODUCTS = ("load_actual_weather_zone", "wind", "solar", "wind_regions", "solar_regions", "load_forecast", "da_prices")


import bz2  # gia tin apompieusi tou .bz2 arxeiou pou katevazoume apo to DWD
from datetime import datetime, timedelta, timezone  # gia tin diaxeirisi twn xronwn kai timestamps
from pathlib import Path  # gia tin diaxeirisi twn arxeiwn kai katalogwn

import matplotlib.pyplot as plt
import numpy as np
import requests

import earthkit.data as ekd
from earthkit.plots import Map


# Rythmiseis
BASE_URL = "https://opendata.dwd.de/weather/nwp/icon-eu/grib/00/t_2m/"
FORECAST_STEPS = ("012", "036")

# Perioxes
REGIONS = {
    "volos": {
        "title": "Volos, GR",
        "domain": [21.0, 25.5, 38.0, 41.0],
    },
    "goteborg": {
        "title": "Göteborg, SE",
        "domain": [9.0, 14.5, 56.5, 59.5],
    },
}

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


def file_name(run_tag: str, step: str) -> str:
    return (
        f"icon-eu_europe_regular-lat-lon_single-level_"
        f"{run_tag}_{step}_T_2M.grib2"
    )


def find_latest_run() -> str:
    """Vriskei to pio prosfato 00 UTC run pou einai diathesimo sto DWD."""
    now_utc = datetime.now(timezone.utc)

    for days_back in range(0, 4):
        candidate = now_utc - timedelta(days=days_back)
        run_tag = candidate.strftime("%Y%m%d") + "00"

        # Elenxoume an iparxei to arxeio gia to step 012
        url = BASE_URL + file_name(run_tag, "012") + ".bz2"
        response = requests.head(url, timeout=20, allow_redirects=True)
        if response.status_code == 200:
            return run_tag

    raise RuntimeError("Den vrethike diathesimo 00 UTC run sto DWD.")


def download_grib(run_tag: str, step: str) -> Path:
    """Katevazei to .bz2 arxeio kai to apothikeyei aposympiesmeno se .grib2."""
    DATA_DIR.mkdir(exist_ok=True)

    fname = file_name(run_tag, step)
    local_path = DATA_DIR / fname
    if local_path.exists():
        return local_path

    url = BASE_URL + fname + ".bz2"
    print(f"Katevazo: {url}")
    response = requests.get(url, timeout=120)
    response.raise_for_status()

    decompressed = bz2.decompress(response.content)
    local_path.write_bytes(decompressed)
    return local_path


def load_field(grib_path: Path):
    source = ekd.from_source("file", str(grib_path))
    return source[0]


def field_values(field) -> np.ndarray:
    return np.asarray(field.to_numpy(), dtype=float)


def crop_to_domain(field, domain) -> np.ndarray:
    """Epistrefei tis raw times mesa sto bounding box (lon_min, lon_max, lat_min, lat_max)."""
    lon_min, lon_max, lat_min, lat_max = domain
    latlon = field.to_latlon(flatten=False)
    lats = np.asarray(latlon["lat"])
    lons = np.asarray(latlon["lon"])
    values = field_values(field)
    mask = (
        (lats >= lat_min) & (lats <= lat_max)
        & (lons >= lon_min) & (lons <= lon_max)
    )
    return values[mask]


def common_scale_for_region(fields, domain) -> tuple[float, float]:
    mins, maxs = [], []
    for f in fields:
        c = crop_to_domain(f, domain)
        mins.append(np.nanmin(c))
        maxs.append(np.nanmax(c))
    return float(min(mins)), float(max(maxs))


def build_ticks(vmin: float, vmax: float) -> np.ndarray:
    span = vmax - vmin
    if span <= 8:
        step = 1.0
    elif span <= 16:
        step = 2.0
    else:
        step = 5.0

    start = step * np.floor(vmin / step)
    end = step * np.ceil(vmax / step)
    return np.arange(start, end + step, step)


def build_levels(vmin: float, vmax: float) -> np.ndarray:
    ticks = build_ticks(vmin, vmax)
    return np.linspace(ticks[0], ticks[-1], 41)


def plot_map(field, run_tag: str, step: str, region_title: str, domain,
             vmin: float, vmax: float, out_png: Path) -> None:
    levels = build_levels(vmin, vmax)
    ticks = build_ticks(vmin, vmax)

    chart = Map(domain=domain)
    chart.contourf(
        field,
        levels=levels,
        cmap="coolwarm",
        extend="both",
    )
    chart.coastlines()
    chart.borders()
    chart.gridlines()
    chart.legend(label="T_2M (raw GRIB values)", ticks=ticks)
    chart.title(
        f"ICON-EU T_2M | {region_title} | Run {run_tag} UTC | +{int(step)} h"
    )

    chart.save(str(out_png))
    plt.close("all")
    print(f"Apothikeftike: {out_png}")


def main() -> None:
    run_tag = find_latest_run()
    print(f"Xrisimopoieitai to run: {run_tag} UTC")

    local_paths = {
        step: download_grib(run_tag, step) for step in FORECAST_STEPS
    }
    fields = {step: load_field(p) for step, p in local_paths.items()}

    for region_key, region in REGIONS.items():
        domain = region["domain"]
        title = region["title"]

        vmin, vmax = common_scale_for_region(fields.values(), domain)
        print(f"[{region_key}] Koini klimaka: {vmin:.1f} ews {vmax:.1f}")

        for step, field in fields.items():
            out_png = HERE / f"{region_key}_t2m_{step}.png"
            plot_map(field, run_tag, step, title, domain, vmin, vmax, out_png)


if __name__ == "__main__":
    main()
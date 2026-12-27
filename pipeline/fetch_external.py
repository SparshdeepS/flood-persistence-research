"""Rebuild data/external from public sources. Only needed to refresh the committed snapshot.

Usage: python pipeline/fetch_external.py [--raw DIR]   (DIR: reuse already downloaded files)
"""
import argparse, json, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "external"
NOAA = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&station=8518750"
        "&begin_date={y}0101&end_date={y}1231&datum=MHHW&time_zone=gmt&units=english&format=csv")
IEM = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={a}&data=p01i&year1=2020&month1=11&day1=1"
       "&year2=2026&month2=12&day2=2&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=0.0001&report_type=3&report_type=4")
YEARS, AIRPORTS = range(2020, 2027), ("NYC", "LGA", "JFK")
URLS = {"sensors.csv": "https://data.cityofnewyork.us/resource/kb2e-tjy3.csv?$limit=5000",
        "b_gthc-hcne.json": "https://data.cityofnewyork.us/resource/gthc-hcne.geojson?$limit=10",
        **{f"tide_8518750_{y}.csv": NOAA.format(y=y) for y in YEARS},
        **{f"rain_{a}.csv": IEM.format(a=a) for a in AIRPORTS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path)
    raw = ap.parse_args().raw or Path(tempfile.mkdtemp())

    def get(item):
        name, url = item
        if not (raw / name).exists():
            with urllib.request.urlopen(url, timeout=180) as r:
                (raw / name).write_bytes(r.read())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, URLS.items()))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.read_csv(raw / "sensors.csv").sort_values("sensor_id").to_csv(OUT / "sensors.csv", index=False)

    tide = pd.concat(pd.read_csv(raw / f"tide_8518750_{y}.csv", skipinitialspace=True) for y in YEARS)
    tide.columns = tide.columns.str.strip()
    tide = tide.rename(columns={"Date Time": "hour_utc", "Water Level": "tide_ft_mhhw"})[["hour_utc", "tide_ft_mhhw"]]
    tide[tide.hour_utc >= "2020-11-01"].dropna().to_csv(OUT / "tide_battery_hourly.csv", index=False)

    # p01i accumulates within the hour, so the hourly total is the maximum report in that hour.
    rain = {}
    for a in AIRPORTS:
        q = pd.read_csv(raw / f"rain_{a}.csv", na_values="M")
        rain[a] = q.groupby(pd.to_datetime(q.valid).dt.floor("h")).p01i.max()
    rain = pd.concat(rain, axis=1).sort_index()
    rain.index.name = "hour_utc"
    rain.to_csv(OUT / "rain_airports_hourly.csv")

    geo = json.loads((raw / "b_gthc-hcne.json").read_text())
    # Thin outlines to about 1 vertex in 15 and 4 decimals. For drawing only.
    rings = [[[round(x, 4), round(y, 4)] for x, y in ring[::15] + ring[-1:]]
             for f in geo["features"] for poly in f["geometry"]["coordinates"] for ring in poly[:1] if len(ring) > 90]
    (OUT / "borough_outlines.json").write_text(json.dumps(rings))


if __name__ == "__main__":
    main()

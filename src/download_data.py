"""Download original releases for local use. Run from the repository root.
H.10 (daily): GBP RXI$US_N.B.UK, JPY RXI_N.B.JA, CAD RXI_N.B.CA,
CHF RXI_N.B.SZ, EUR RXI$US_N.B.EU, AUD RXI$US_N.B.AL,
KRW RXI_N.B.KO, INR RXI_N.B.IN.
H.15 (daily): UST2 RIFLGFCY02_N.B, UST10 RIFLGFCY10_N.B.
EIA RCLC2, daily WTI futures contract 2, Data 1, columns A/B.
Cboe SPX (DATE, SPX) and VIX (DATE, CLOSE).
"""
import csv
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

FILES = {
    "CBOE_SPX.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv",
    "CBOE_VIX.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "EIA_RCLC2d.xls": "https://www.eia.gov/dnav/pet/hist_xls/RCLC2d.xls",
    "FRB_H10.zip": "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&filetype=zip",
    "FRB_H15.zip": "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&filetype=zip",
}


def validate(path, data):
    if path.suffix == ".zip":
        with ZipFile(io.BytesIO(data)) as z:
            if any(n.lower().endswith("_data.xml") for n in z.namelist()):
                return
    elif path.suffix == ".xls":
        import xlrd
        book = xlrd.open_workbook(file_contents=data)
        if book.sheet_by_name("Data 1").ncols >= 2:
            return
    else:
        rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        field = "SPX" if "SPX" in path.name else "CLOSE"
        first = next(rows)
        if first.get("DATE") and first.get(field):
            return
    raise ValueError(f"Unexpected release format for {path.name}")


def main():
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, url in FILES.items():
        path = raw / name
        try:
            if path.exists():
                validate(path, path.read_bytes())
                print("Using existing", path)
                continue
            with urlopen(url, timeout=180) as response:
                data = response.read()
            validate(path, data)
            with path.open("xb") as out:
                out.write(data)
            print("Saved", path)
        except Exception as error:
            failed.append(name)
            print(name, url, error)
    if failed:
        raise SystemExit("Check provider formats or supply locally: " + ", ".join(failed))


if __name__ == "__main__":
    main()

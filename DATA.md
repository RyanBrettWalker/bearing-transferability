# Data

None of the datasets are redistributed here. Download them to the paths below (relative to the repository root).

## Paderborn (KAt Bearing DataCenter)
- Source: Paderborn University, KAt Bearing DataCenter (Lessmeier et al., 2016). Licence: CC BY-NC 4.0.
- 32 bearings (K001-K006 healthy, KA/KI/KB damaged), each a `.rar` archive with `.mat` recordings and PDF documentation.
- `scripts/get_paderborn.ps1` downloads and unpacks all 32 archives on Windows (needs 7-Zip; edit `$sz` if it is installed elsewhere). On Linux/macOS download the same archives from the DataCenter and unpack with `unrar x`.
- Layout: `data/paderborn/raw/<bearing>/<recording>.mat` and the documentation PDFs in the same folders. `src/paderborn_meta.py` then writes `data/paderborn/recordings.csv` and `bearings.csv`.

## CWRU (Case Western Reserve University Bearing Data Center)
- Source: https://engineering.case.edu/bearingdatacenter
- Used: 48 kHz drive-end fault data and the normal baseline data.
- Save the two web pages "48k Drive End Bearing Fault Data" and "Normal Baseline Data" as `data/cwru/48k-drive-end-bearing-fault-data.html` and `data/cwru/normal-baseline-data.html` (they map file numbers to labels), and download the linked `.mat` files to `data/cwru/raw/<number>.mat`. Check that each download is complete (some downloads were truncated silently).
- `src/cwru_meta.py` then writes `data/cwru/metadata.csv`. Files 98 and 99 have no RPM field; the nominal speed is used.

## UORED-VAFCLS (University of Ottawa)
- Source: Sehri, Dumond & Bouchard, Data in Brief 49 (2023) 109327; Mendeley Data doi:10.17632/y2px5tg92h.5. Licence: CC BY 4.0.
- Download the 60 `.mat` files (`<H|I|O|B|C>_<bearing>_<state>.mat`, states 0 healthy, 1 developing, 2 faulty) to `data/uored/raw/`.
- `src/data.py` builds `data/uored/metadata.csv` on first use.

## NREL wind-turbine gearbox (illustration only)
- Sheng (2014), doi:10.25984/1844194, Open Energy Data Initiative; CC BY 4.0. Used only for the manual cepstrum illustration (MATLAB code, see README).

## In-house rig
- `data/gear_rig_raw/*.lvm` (LabVIEW text files, 25.6 kHz, tri-axial accelerometer + tachometer). Available from the authors on request.

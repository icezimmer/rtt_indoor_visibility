# `generate_data.py`

`generate_data.py` generate the data used in the paper from the three source datasets in `data/raw`:

- UVIndoorLoc
- Feng1
- Feng2

The original files are never modified. Generated CSV files use this path:

```text
data/processed/<dataset>/<scenario>/<device>/<split>.csv
```

Run the generator from the repository root:

```bash
.venv/bin/python generate_data.py
```

The script has no command-line options and replaces an existing generated CSV
when the same combination is generated again.

## Common column convention

Columns use the following order when the information exists in the source:

```text
timestamp,x,y,z,d1,...,dN,std1,...,stdN,
rssi1,...,rssiN,n1,...,nN,nlos1,...,nlosN,
r1,...,rN,ori_ap1,...,ori_apN,ori
```

An unavailable family of columns is omitted. The generator does not create
placeholder columns for information which a source dataset does not provide.
APs are numbered locally from `1` to `N` in every output.

The two common missing-measurement values are:

| Measurement | Output sentinel |
| --- | ---: |
| RTT or RTT-derived distance | `-1000` |
| RSS | `-200` |

These sentinels apply to missing measurements, not to column families which are
absent from the source.

## UVIndoorLoc

### Inputs

```text
data/raw/uvindoorloc/00_aps.csv
data/raw/uvindoorloc/01_training.csv
data/raw/uvindoorloc/02_test1.csv
data/raw/uvindoorloc/02_test2.csv
```

The devices are `poco`, `gp10`, and `s24u`; the output splits are `train`,
`test1`, and `test2`.

| Output scenario | Source rows | Source APs |
| --- | --- | --- |
| `s01` | all `S01` | AP1-AP8 |
| `s01a` | `S01` with `y < 1.5 m` | AP5-AP8 |
| `s01b` | `S01` with `y >= 1.5 m` | AP1-AP4 |
| `s02` | all `S02` | AP9-AP14 |
| `s03` | all `S03` | AP15-AP20 |

The complete output schema is:

```text
timestamp,x,y,z,d*,std*,rssi*,n*,nlos*,r*,ori_ap*,ori
```

Transformations:

- `d*`: source `dist_ap*`, converted from millimetres to metres.
- `std*`: source `std_ap*`, converted from millimetres to metres.
- `rssi*`, `n*`, and `nlos*`: copied from the matching source AP.
- `r*`: three-dimensional geometric distance calculated from the sample and AP
  coordinates.
- `ori_ap*`: signed horizontal angle in degrees from the device heading to the
  direction of the corresponding AP. Values lie in $[-180,180)$: zero means
  that the device is facing the AP, positive values place the AP
  counterclockwise from the device heading, and values near $\pm180$ mean that
  the device is facing away from the AP. The value is left empty if the sample
  and AP have identical horizontal coordinates.
- `ori`: source orientation of the device in degrees, where zero points along
  the positive X axis and angles increase counterclockwise.
- Source RTT sentinel `-1000000 mm` becomes `-1000`.
- Source RSS sentinel `-200` remains `-200`.
- Rows with no available RTT for any AP in the output scenario are omitted.
- Output rows are sorted by `timestamp`.

## Feng1

The output device is `lg`, with `train` and `test` splits.

| Output scenario | Source file prefix | APs |
| --- | --- | --- |
| `building_floor` | `dataset_building_floor` | AP1-AP13 |
| `office` | `database_office` | AP1, AP6, AP7 |
| `apartment` | `database_apartment` | AP2-AP5 |

The unnamed first source column is a saved row index and is discarded. The
output schema is:

```text
x,y,d1,...,dN,rssi1,...,rssiN,nlos1,...,nlosN,r1,...,rN
```

The ordered AP coordinates are read from
`Floor+office+apartment_AP_coords.txt`. Each `r*` value is the two-dimensional
geometric distance in metres between the sample and its corresponding AP.

## Feng2

The output device is `gp3`, with `train` and `test` splits.

| Output scenario | Source file prefix | Raw APs used | Output APs |
| --- | --- | --- | --- |
| `corridor` | `database_corridor` | AP2-AP5 | AP1-AP4 |
| `lecture_theatre` | `database_lecture_theatre` | AP1-AP5 | AP1-AP5 |
| `office` | `database_office` | AP1-AP5 | AP1-AP5 |

The output schema is the same available subset as Feng1:

```text
x,y,d1,...,dN,rssi1,...,rssiN,nlos1,...,nlosN,r1,...,rN
```

The ordered AP coordinates are read from
`lecture theatre+office+corridor_AP_position.txt`. Each `r*` value is the
two-dimensional geometric distance in metres between the sample and its
corresponding AP.

### Feng2 corridor AP numbering

The Feng2 documentation describes the corridor scenario as having **4 APs**,
and the AP-coordinate file also provides exactly **4 coordinate pairs**.
However, both raw corridor CSV files contain columns named AP1 through AP5.

The raw AP1 is treated as an erroneous placeholder because all of its values in
both splits indicate an unavailable AP:

- every `AP1 RTT(mm)` value is `100000`, the source missing-RTT sentinel;
- every `AP1 RSS(dBm)` value is `-200`, the source missing-RSS sentinel.

Consequently, raw AP1 is omitted rather than emitted as an unavailable fifth
AP. Raw AP2, AP3, AP4, and AP5 are renumbered locally as output AP1, AP2, AP3,
and AP4, respectively. The first coordinate pair belongs to raw AP2/output
AP1, the second to raw AP3/output AP2, and so on. This renumbering is applied
consistently to `d*`, `rssi*`, `nlos*`, and `r*`.

For both Feng datasets:

- RTT is converted from millimetres to metres.
- Source RTT sentinel `100000 mm` becomes `-1000`.
- Source RSS sentinel `-200` remains `-200`.
- A blank RTT or RSS cell is normalized to its matching output sentinel.
- `LOS APs` is converted to one `nlos*` column per local AP: `0` means the AP
  appears in the LOS list and `1` means it does not.
- `r*` is calculated from the sample and AP coordinates in the horizontal
  plane.

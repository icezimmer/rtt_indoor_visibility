# UVIndoorLoc-RTT&RSSI dataset

The *UVIndoorLoc-RTT&RSSI* is a multi-scenario dataset with Wi-Fi Fine Time Measurements and RSSI measurements for indoor localization problems. 

## Description

The *UVIndoorLoc-RTT&RSSI* dataset covers a surface of $534 m^2$ with 228 reference locations distributed over three scenarios. The measurements were collected using 3 different Android smartphones from 20 access points (APs) deployed in the scenarios. 

### Scenarios

- Scenario 1 (`S01`): Laboratoty ($9.02 m \times 6.57 m$) and long corridor ($62.61 m \times 2.16 m$) 
- Scenario 2 (`S02`): Large meeting room ($18.25 m \times 10.26 m$)
- Scenario 3 (`S03`): Auditorium ($16.38 m \times 9.29 m$)

### Reference points
We used the following distribution of reference points for each scenario:

- `S01`:
  - Laboratory: 28 training locations and 18 testing locations.
  - Corridor: 26 training locations and 21 testing locations.
- `S02`: 60 training locations and 30 testing locations.
- `S03`: 27 training locations and 18 testing locations.

Each reference location has an ID with the `S[NN]P[T][MM]` format, where:
- `[NN]` is the scenario ID
- `[T]` is either `0` for training or `1` for evaluation
- `[MM]` is the location number within scenario and type

For example, the reference point `S02P115` is the 15th testing location of scenario 2. 

### Access Points
The following devices were deployed in each scenario.

- Google Nest WiFi Pro (model G6ZUC):
  - 8 deployed in `S01`: AP1-AP8
  - 6 deployed in `S02`: AP9-AP14
  - 6 deployed in `S03`: AP15-AP20

The APs where deployed at a $0.52m$ height.

**IMPORTANT**: Only 8 Google Nest WiFi Pro were available, so some APs are shared within scenarios.


### Android devices
The following Android devices were used to collect data from the deployed APs.

- `POCO`: Xiaomi Poco X3 Pro (model M2102J20SG)
- `GP10`: Google Pixel 10 (model GK2MP)
- `S24U`: Samsung Galaxy S24 Ultra (model SM-S928B/DS)

The devices were placed on a tripod at $0.8m$ height.


### Data collection
Each Android smartphone had installed and running the [WifiRTTChecker](https://play.google.com/store/apps/details?id=com.davidperez.tfgwifirtt) application, configured to collect data during 60 seconds at 10Hz. However, due to battery restrictions, the sampling real sampling rate is variable and far from the 10Hz.


### Collected samples
The following table summarizes the amount of collected samples for each device in each scenario:  

| Scenario | Subset     |   POCO |   GP10 |   S24U |   Total |
|:---------|------------|-------:|-------:|-------:|--------:|
| `S01`    | Training   |  18383 |   5361 |  12231 |   35975 |
| `S01`    | Test Day 1 |  13316 |   3895 |   8803 |   26014 |
| `S01`    | Test Day 2 |  13574 |   3858 |   8742 |   26174 |
| `S02`    | Training   |  26944 |   7160 |  16719 |   50823 |
| `S02`    | Test Day 1 |  13292 |   3575 |   8328 |   25195 |
| `S02`    | Test Day 2 |  14972 |   3587 |   8387 |   26946 |
| `S03`    | Training   |  12416 |   3215 |   7256 |   22887 |
| `S03`    | Test Day 1 |   8285 |   2199 |   5005 |   15489 |
| `S03`    | Test Day 2 |   8067 |   2155 |   5023 |   15245 |
| **Total**    || 129249 |  35005 |  80494 |  244748 |

- **Total training samples**: 109685
- **Total testing samples**: 135063
  
## Files structure
The *UVIndoorLoc-RTT&RSSI* dataset is organized as follows:

- `raw` directory: contains the raw measurments collected by the Android devices and stored in CSV files. These files use the format `scenario_phone_point_n.csv`, where `scenario` is the scenario id, `phone` is the device used to collect the samples, `point` refers to the reference location and `n` is the measurement session. In addition, this directory also contains:
  - `aps` directory: contains a CSV file for each scenario with information regarding the deployed APs. These files contain the `id`, `mac`, `x`, `y` and `z` coordinates, and `orientation` of each AP.
  - `locations` directory: contains a CSV file for each scenario with information regarding the reference locations. These files contain the `id`, `x`, `y` and `z` coordinates, `orientation` and `type` (training or testing) of each referelence loation. In addition, the directory contains the `nlos_level.csv` file, with information regarding NLOS level from every reference location to each deployed AP, where `0` stands for LOS, `1` for partial NLOS and `2` for full NLOS.
- `00_aps.csv` file: contains the location information of the deployed APs across all scenarios. The file contains the `id`, `scenario`, `x`, `y` and `z` coordinates, and `orientation` of each AP.
- `00_locations.csv` file: contains the information regarding the reference location across all scenarios. The file contains the `id`, `scenario`, `x`, `y` and `z` coordinates, `orientation` and `type` (training or testing) of each reference location.
- `01_training.csv` file: generated **training** dataset built combining the measurements collected by all Android smartphones in all training reference locations across all scenarios. The CSV contains the following attributes:
  - `dist_ap[1-20]` (col 1-20): average measured distance to each AP. Missing value: -1000000.
  - `std_ap[1-20]` (col 21-40): standard deviation of the measured distance to each AP. Missing value: 0.
  - `rssi_ap[1-20]` (col 41-60): average RSSI of each AP. Missing value: -200.
  - `meas_ap[1-20]` (col 61-80): measurements used to calculate the distance to each AP. 
  - `nlos_ap[1-20]` (col 81-100): `0` for LOS, `1` for partial NLOS and `2` for full NLOS. Missing value: -1
  - `x`, `y`, `z` (col 101, 102 and 103): coordinates of the reference location.
  - `orientation` (col 104): orientation of the smartphone
  - `location_id` (col 105): reference location id (`S[NN]P[T][MM]`).
  - `scenario` (col 106): scenario id (`S01`, `S02`, `S03`).
  - `smartphone` (col 107): device id (`POCO`, `GP10`, `S24U`).
  - `timestamp_start` (col 108): timestamp at which the ranging operation was requested.
  - `delta_start` (col 109): difference of `timestamp_start` in consecutive samples measured in each location.
  - `timestamp_end_ap[1-20]` (col 110-129): timestamp at which the ranging was completed for each AP. Missing value: -1. 
- `02_test1.csv` file: generated **testing** dataset built combining the measurements collected by all Android smartphones in all testing reference locations across all scenarios. These testing measurements were collected the **same day** as the training measurements. The file contains the same attributes as the `01_training.csv` file.
- `02_test2.csv` file: generated **testing** dataset built combining the measurements collected by all Android smartphones in all testing reference locations across all scenarios. These testing measurements were collected the a **different day** than the training measurements. The file contains the same attributes as the `01_training.csv` file.
- `generate_dataset.py` script: Python script used to generate the dataset from raw CSV files. Example usage:
  ```bash
  python generate_dataset.py
    --raw-data-dir raw 
    --aps-dir raw/aps 
    --locations-dir raw/locations 
    --output-dir .
  ```
- `requirements.txt` file: the list of dependencies required to run the `generate_dataset.py` script.



## License
[![License: CC BY 4.0](https://licensebuttons.net/l/by/4.0/80x15.png)](https://creativecommons.org/licenses/by/4.0/)


*UVIndoorLoc-RTT&RSSI* © 2026 is licensed under <a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution 4.0 International</a><img src="https://mirrors.creativecommons.org/presskit/icons/cc.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;"><img src="https://mirrors.creativecommons.org/presskit/icons/by.svg" alt="" style="max-width: 1em;max-height:1em;margin-left: .2em;">

This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given.
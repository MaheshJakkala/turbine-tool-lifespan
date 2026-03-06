# Dataset

## File

`COMP1801_Coursework_Dataset.csv`

Place this file directly in the `data/` directory before running the notebook.

## Schema

| Column | Type | Description |
|---|---|---|
| `Lifespan` | float | Target — operational lifespan in hours |
| `partType` | string | Component type: Blade / Nozzle / Block |
| `microstructure` | string | Crystal grain structure: equiGrain / singleGrain / colGrain |
| `coolingRate` | int | Post-forge cooling rate |
| `quenchTime` | float | Quench process duration (mins) |
| `forgeTime` | float | Forging duration (mins) |
| `HeatTreatTime` | float | Heat treatment duration (hours) |
| `Nickel%` | float | Nickel alloy composition (%) |
| `Iron%` | float | Iron alloy composition (%) |
| `Cobalt%` | float | Cobalt alloy composition (%) |
| `Chromium%` | float | Chromium alloy composition (%) |
| `smallDefects` | int | Count of small surface defects |
| `largeDefects` | int | Count of large surface defects |
| `sliverDefects` | int | Count of sliver-type defects |
| `seedLocation` | string | Grain seed placement location during casting |
| `castType` | string | Casting method |

## Properties

- **Records:** 1,000 turbine blade components
- **Missing values:** None
- **Duplicates:** None
- **Split for classification:** 495 below 1500 hrs / 505 above 1500 hrs (~balanced)

> ⚠️ This dataset is from academic coursework (COMP1801). Please ensure you have the right to use and share it before making the repository public.

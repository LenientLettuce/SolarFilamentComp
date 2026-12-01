# Date-separated H-alpha pretraining data

The paired images and masks are in `data/`. Use `pairs.csv` to select the verified files. It records each observation date, the image and mask paths, hash values, image dimensions, and the distance to the nearest observation in each reference set. `verification.json` contains the final totals.

## Selection

The reference sets are the 707 local Kaggle training observations, all 180 local Kaggle test observations, and the 36 observations from the SWEFil training allowlist. The [public MAGFiLO annotations](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/J6JNVK) contain 2,045 masks across all 180 test observations. The annotations were checked for coverage, and the test images were used for date and image hash verification.

For [Solar Situation Awareness v3](https://doi.org/10.57760/sciencedb.space.03541), the eligible pairs sit outside the entire Kaggle acquisition span and more than 90 UTC calendar days from each reference observation. The archive index lists 4,625 H-alpha images and 3,836 filament masks. Exactly 3,793 share an observation filename, of which 1,718 meet the restrictions. The record publishes the data under CC BY 4.0. The selected files retain the original 512 × 512 JPEG images and NumPy binary masks. Each extracted file was checked against the ZIP member size and CRC.

The [AHAS archive](https://zenodo.org/records/21582245) contains 695 CHASE training pairs with dates in their filenames. Keeping the eligible manual Solar Situation Awareness masks first and applying the same 90-day buffer leaves 459 AHAS pairs from August 30, 2024 through December 31, 2025. All AHAS masks are the original 2048 × 2048 binary PNGs. For 351 pairs, the source image is 2304 × 2313. Those images were resized to the mask grid using the [authors' full-frame linear resize](https://github.com/irisaltHu/MORDEN/blob/main/segmentation/inference.py). Three resized images were spot-checked with mask overlays. The original ZIP matched the publisher's MD5 checksum. The AHAS release is CC BY 4.0.

The final subsets were compared using UTC observation dates and decoded grayscale image hashes. The date buffer limits the possibility of recurring filament structures across datasets. These releases provide full-disk binary labels, so separate filament instances within a disk cannot be counted from their annotations.

| Dataset | Verified pairs | Masks with filament pixels | Nearest Kaggle test observation |
| --- | ---: | ---: | ---: |
| Solar Situation Awareness | 1,718 | 1,715 | 207 days |
| AHAS | 459 | 459 | 764 days |
| Combined | 2,177 | 2,174 | 207 days |

The nearest dates between the two external datasets are 91 days apart. The verification found no identical decoded images between the two or against Kaggle train, Kaggle test, or the SWEFil allowlist.

## Reproduce

The verification scripts expect NumPy, Pillow and OpenCV. The original local ZIP64 index is stored in the Git-ignored `source_index/` directory. Restore that index from the Science Data Bank archive for a fresh checkout. The AHAS archive is available from the linked Zenodo release. From the repository root:

```text
python transfer_datasets/solar_external/fetch_solar_situation.py --index transfer_datasets/solar_external/source_index/solar_v3_zip_index.bin
python transfer_datasets/solar_external/verify_subsets.py --solar-index cache/solar_external/solar_situation_members/pairs.csv --solar-root cache/solar_external/solar_situation_members
```

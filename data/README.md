# Data folder

**Do not confuse the older ChemicalManufacturingProcess dataset with the new one.**

Use the published **Laboratory.csv** from:
https://doi.org/10.6084/m9.figshare.c.5645578.v3

It accompanies: Žagar, J. & Mihelič, J. (2022). *Big data collection in pharmaceutical manufacturing and its use for product quality predictions*. Scientific Data 9, article 99. https://doi.org/10.1038/s41597-022-01203-x

The source documents report 1,005 rows, 53 columns (47 independent and 6 dependent). This starter is set up for **overall `batch_yield`** as the regression target. The complete source data is deliberately not redistributed in this ZIP; download it yourself from the publisher and confirm usage terms.

`tbl_yield` and other finished-product outcome fields **must not** be used as predictors in a pre-outcome model. The default code suggests only conservatively named material and batch columns; review all candidates against the published data dictionary.

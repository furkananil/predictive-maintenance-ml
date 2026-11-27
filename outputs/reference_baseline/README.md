# Reference baseline provenance

`source_notebook_model_comparison.csv` transcribes the rounded table embedded in the supplied, unmodified `source_reference/proje.ipynb` (cell 9). It is a pre-refactor reference. The source notebook reports Gradient Boosting mean CV F1 as 0.8331 to four decimals.

`user_supplied_reference_scores.csv` records the more precise figures in the final-audit request. Its Gradient Boosting CV F1 is 0.835643, which differs from the source notebook rounded value. Both are retained without adjustment; neither is a newly run result.

The modular package had no generated result files before this audit. These snapshots preserve the supplied notebook baseline. New run artifacts are saved separately and do not overwrite these files.

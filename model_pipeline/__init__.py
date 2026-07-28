"""End-to-end delivery-time pipeline: explore, select, calibrate, ship.

The scripts here run in order (see README.md):

    eda_report.py   recover the process from the file        -> EDA_report.md
    bakeoff.py      rank 47 tuned candidates by repeated CV  -> bakeoff_results.csv
    intervals.py    choose the interval rule the error shape allows
    final_model.py  fit, evaluate, calibrate the band, ship  -> final_model.pkl

`serve.py` is the inference entry point and the only module the API imports.
"""

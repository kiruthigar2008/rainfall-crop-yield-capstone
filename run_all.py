"""One command to reproduce everything: python run_all.py"""
import runpy
from pathlib import Path

from src import pipeline

if not (Path(__file__).resolve().parent / "data" / "raw" / "crop_yield.csv").exists():
    print("WARNING: data/raw/crop_yield.csv not found - using SYNTHETIC demo data. "
          "Copy your Kaggle crop_yield.csv into data/raw/ and run again for real results.")
pipeline.main()
runpy.run_module("src.build_report", run_name="__main__")

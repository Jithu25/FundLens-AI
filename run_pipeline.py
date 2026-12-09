
import subprocess
import sys

# Steps in the FundLens AI pipeline

steps = [
    "src/multiple_funds.py",
    "src/feature_engineering.py",
    "src/clustering.py",
    "src/anomaly_detection.py",
     "src/risk_classification.py",
     "src/validate_project.py"
]

print("\n================================")
print("       FUNDLENS AI PIPELINE")
print("================================")

for step in steps:

    print(f"\nRunning: {step}")

    result = subprocess.run(
        [sys.executable, step]
    )

    if result.returncode != 0:

        print(f"\nPipeline failed at: {step}")
        sys.exit(1)

    print(f"Completed: {step}")

print("\n================================")
print("PIPELINE COMPLETED SUCCESSFULLY")
print("================================")

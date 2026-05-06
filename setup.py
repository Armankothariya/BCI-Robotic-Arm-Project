from setuptools import setup, find_packages

setup(
    name="bci_pipeline",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        'numpy',
        'scikit-learn',
        'xgboost',
        'pandas',
        'scipy',
        'joblib',
        'requests',
    ],
    entry_points={
        'console_scripts': [
            'run-bci-pipeline=src.pipeline.run_pipeline:main',
            'run-bci-phase2=src.pipeline.run_phase2_pipeline:main',
        ],
    },
)

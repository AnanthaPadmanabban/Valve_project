CVD Multi-Objective Optimization using MATLAB

This MATLAB script performs data-driven modeling and multi-objective optimization for CVD (Chemical Vapor Deposition) experimental results.

Description

The program:

Loads experimental data from Excel/CSV files

Trains linear regression models for:

Porosity (%)

Hardness (MHV)

Surface Roughness (Micron)

Evaluates model performance using MSE and R²

Performs multi-objective optimization using a custom Genetic Algorithm

Generates convergence and sensitivity analysis plots

Optimization Objective

Maximize Hardness

Minimize Roughness

Minimize Porosity

A weighted fitness function is used to balance all three objectives.

Required Dataset Format

The input file must contain the following column headers exactly:

Temp
Hours
Thickness
porosity(%)
hardness(MHV)
Roughness (Micron)

Column names are case-sensitive and must match exactly.

How to Run

Open MATLAB.

Run the script.

Select the dataset when prompted.

View model evaluation results, optimal parameters, and plots.

Requirements

MATLAB

Statistics and Machine Learning Toolbox

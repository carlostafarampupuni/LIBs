"""
Physics models (PyBaMM) fitted to your own data.

    halfcell  cathode ‖ Li-metal coin cells: rate capability, fitted series
              resistance and diffusivity
    plating   anode-free / metal plating: apparent plating kinetics from the
              measured overpotential, and a plating-dominated DFN
    electrode any electrode vs Li metal (DFN): charge, discharge, impedance
    published a published silicon | NCA cell, to check the method
    study     notebooks/pybamm.ipynb: your data against the model, and the
              rate, limits, thickness, size, EIS, temperature and recipe questions
    run       `libs model`: everything a project's notebooks/model.yaml asks for

Needs PyBaMM: pip install -e ".[modelling]"
"""

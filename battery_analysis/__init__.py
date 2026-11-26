"""
battery_analysis
=================
Config- and database-driven successor to the flat `battery_analysis`
scripts. See the top-level Project class for the main entry point:

    from battery_analysis.project import Project
    project = Project("path/to/LIBs")
    project.import_eis()
    project.fit_eis()
    project.analyze_eis()
    project.plot_eis()
"""

from .engine_info import engine_version as _engine_version

__version__ = _engine_version()   # from pyproject.toml, the one place the version is set

# The product name shown to users. Change it here (and in README.md) to rename the app.
APP_NAME = "LIBs"

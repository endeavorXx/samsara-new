import os
import importlib

# Get directory of the current package
package_dir = os.path.dirname(__file__)

# Loop through all Python files in this folder
for filename in os.listdir(package_dir):
    if filename.endswith(".py") and filename != "__init__.py":
        module_name = filename[:-3]  # remove ".py"
        importlib.import_module(f"{__name__}.{module_name}")

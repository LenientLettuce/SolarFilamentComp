"""Execute and save every cell using the active Python environment."""
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root/'tests/Filament_Inference_Fixes.ipynb'
os.environ['PATH'] = str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ['MPLBACKEND'] = 'Agg'
runtime = root/'tests/inference_fixes_run/notebook_runtime'
runtime.mkdir(parents=True, exist_ok=True)
os.environ['JUPYTER_RUNTIME_DIR'] = str(runtime/'jupyter')
os.environ['IPYTHONDIR'] = str(runtime/'ipython')
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=3600, kernel_name='python3',
                        resources={'metadata': {'path': str(root)}})
try:
    client.execute()
finally:
    nbformat.write(notebook, path)
print('Executed and saved:', path)

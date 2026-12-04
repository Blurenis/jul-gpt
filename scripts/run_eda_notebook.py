"""Execute the EDA with IPython in-process and persist standard notebook outputs."""
from pathlib import Path

from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import nbformat
from nbformat.v4 import new_output

root = Path(__file__).resolve().parents[1]
path = root / "notebooks" / "01_eda.ipynb"
notebook = nbformat.read(path, as_version=4)
shell = InteractiveShell.instance()
count = 0

for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    count += 1
    with capture_output() as capture:
        result = shell.run_cell(cell.source, store_history=True)
    if not result.success:
        raise result.error_before_exec or result.error_in_exec
    cell.execution_count = count
    cell.outputs = [
        new_output("display_data", data=item.data, metadata=item.metadata)
        for item in capture.outputs
    ]
    if capture.stdout:
        cell.outputs.insert(0, new_output("stream", name="stdout", text=capture.stdout))
    if capture.stderr:
        cell.outputs.append(new_output("stream", name="stderr", text=capture.stderr))

nbformat.validate(notebook)
nbformat.write(notebook, path)
print(f"Executed {count} code cells in {path.name}")

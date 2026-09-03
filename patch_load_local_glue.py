"""
Monkey-patch datasets.load_dataset so that any call matching
('glue', <task>) is redirected to load_from_disk() on our locally
pre-downloaded copy, instead of hitting the network (which fails under
this old datasets==2.11.0 against the current Hub's Parquet-based GLUE
format). All other load_dataset calls (e.g. squad) are left untouched.

Usage: import this module BEFORE importing/running anything that calls
datasets.load_dataset, e.g.:
    python -c "import patch_load_local_glue; exec(open('Src/Dataset_Tokenize/Dataset_Tokenize.py').read())"
or insert `import patch_load_local_glue` at the top of the target script.
"""
import datasets

LOCAL_GLUE_BASE = "/home/m143140016/reference_repos/DoRA/local_glue_data"

_original_load_dataset = datasets.load_dataset

def _patched_load_dataset(*args, **kwargs):
    if len(args) >= 1 and args[0] == "glue" and len(args) >= 2:
        task = args[1]
        path = f"{LOCAL_GLUE_BASE}/{task}"
        print(f"[patch] redirecting load_dataset('glue', '{task}') -> load_from_disk('{path}')")
        return datasets.load_from_disk(path)
    return _original_load_dataset(*args, **kwargs)

datasets.load_dataset = _patched_load_dataset
print("[patch] datasets.load_dataset patched: glue tasks will load from local disk")

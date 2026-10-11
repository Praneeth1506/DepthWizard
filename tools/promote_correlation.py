#!/usr/bin/env python3
"""Promote a correlation already recorded in a scene's prose to a field.

A one-off migration for scenes built before `accuracy_context` carried a
`height_correlation`. Run it against a work directory's scenes after
rebuilding them; scenes that record no correlation are left alone, and the
viewer then shows only its generic caveat for those.

Usage::

    ./.venv/bin/python tools/promote_correlation.py


The figure is not recomputed: it is lifted out of the scene's own calibration
caveats, where the run that measured it wrote it. The viewer then reads a
field instead of parsing a sentence, which is the difference between data and
a regex that breaks when someone rewords a caveat.
"""
import json, pathlib, re, sys

changed = []
ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'demo_data/scenes')

for path in sorted(ROOT.glob('*/scene.json')):
    meta = json.loads(path.read_text())
    context = meta.get('accuracy_context') or {}
    caveats = (meta.get('calibration') or {}).get('caveats') or []
    found = []
    for text in caveats:
        found += re.findall(r'correlation of ([+-]?\d+\.\d+)', text)
    if not found:
        continue
    if len(set(found)) != 1:
        print(f'{path}: {len(set(found))} different correlations recorded, skipped')
        continue
    value = float(found[0])
    summary = (meta.get('calibration') or {}).get('summary') or {}
    context['height_correlation'] = {
        'value': value,
        'reference': summary.get('dem_label') or 'the reference surface this scene was anchored on',
        'source': ('lifted from this scene\'s own calibration caveats, where the '
                   'run that measured it recorded it; see docs/PROJECT_CONTEXT.md '
                   'sections 4.6 and 4.9'),
    }
    meta['accuracy_context'] = context
    path.write_text(json.dumps(meta, indent=2) + '\n')
    changed.append((path.parent.name, value))

for name, value in changed:
    print(f'{name}: recorded height correlation {value}')
if not changed:
    print('no scene records a correlation in its caveats')
    sys.exit(1)

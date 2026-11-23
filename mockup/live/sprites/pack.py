"""Bundle sprite atlases into sprites.js (data URIs) so the page works from file://."""
import base64, glob, json, os
here = os.path.dirname(os.path.abspath(__file__))
out = {}
for meta in sorted(glob.glob(os.path.join(here, '*.json'))):
    name = os.path.splitext(os.path.basename(meta))[0]
    png = os.path.join(here, name + '_atlas.png')
    if not os.path.exists(png):
        continue
    out[name] = dict(meta=json.load(open(meta)), png='data:image/png;base64,' + base64.b64encode(open(png, 'rb').read()).decode())
open(os.path.join(here, 'sprites.js'), 'w').write('window.SPRITES = ' + json.dumps(out) + ';\n')
print(list(out))

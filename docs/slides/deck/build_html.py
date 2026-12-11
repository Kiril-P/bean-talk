import json, sys, pathlib
deck = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
order = json.loads((deck/"deck.json").read_text())["order"]
css = (deck/"deck.css").read_text()
secs = "\n".join((deck/"slides"/f"{s}.html").read_text() for s in order)
check = '<svg viewBox="0 0 24 24" width="40" height="40" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M8 12l3 3 5-6"/></svg>'
secs = secs.replace('<x-icon name="CheckCircle"></x-icon>', check)
html = f"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>@page {{ size: 1920px 1080px; margin: 0 }} html,body {{ margin:0 }}
{css}
section {{ width:1920px; height:1080px; overflow:hidden; page-break-after: always; }}
aside {{ display:none }} *, *::before, *::after {{ animation: none !important; }}
</style></head><body>{secs}</body></html>"""
out.write_text(html)

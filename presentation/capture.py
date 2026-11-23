"""Render every slide to a 1920x1080 PNG with headless Chrome and join them into a PDF.

Usage: python3 capture.py [OUT_DIR]   (default: presentation/out)
"""
import os, subprocess, sys
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'out')
os.makedirs(out, exist_ok=True)
chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
n = open(os.path.join(here, 'deck.js')).read().count('{ // ') 
paths = []
for i in range(1, n + 1):
    png = os.path.join(out, f'slide-{i:02d}.png')
    url = f'file://{here}/index.html?capture&slide={i}'
    subprocess.run([chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--window-size=1920,1080',
                    '--virtual-time-budget=4000', f'--screenshot={png}', url], capture_output=True)
    paths.append(png)
    print('slide', i)
ims = [Image.open(p).convert('RGB') for p in paths]
pdf = os.path.join(out, 'Bean_Talk_checkin.pdf')
ims[0].save(pdf, save_all=True, append_images=ims[1:], resolution=96)
print(pdf)
